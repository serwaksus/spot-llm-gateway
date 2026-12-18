// Fast 50-Gbps parallel GCS->NVMe downloader v3 for GCP VMs (GCS gRPC DirectPath + 64-worker HTTP/1.1 fallback).
// Uses GCE default metadata credentials (100% offline via Private Google Access).
// Round-robin interleaves chunks across all shards so workers saturate ALL GCS storage servers + NVMe RAID0!
//
// Usage: gcs-fast-pull -bucket my-llm-models-usc1 -dest /mnt/nvme/models -suffix .gguf -workers 64 -chunk-mb 64
package main

import (
	"context"
	"crypto/tls"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"net"
	"net/http"
	"net/url"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"

	"cloud.google.com/go/storage"
	"google.golang.org/api/option"
)

const metaTokenURL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"

type tokenMgr struct {
	mu      sync.Mutex
	token   string
	expires time.Time
	client  *http.Client
}

func (tm *tokenMgr) get() (string, error) {
	tm.mu.Lock()
	defer tm.mu.Unlock()
	if tm.token != "" && time.Now().Before(tm.expires) {
		return tm.token, nil
	}
	req, err := http.NewRequest("GET", metaTokenURL, nil)
	if err != nil {
		return "", err
	}
	req.Header.Set("Metadata-Flavor", "Google")
	resp, err := tm.client.Do(req)
	if err != nil {
		return "", err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 200 {
		b, _ := io.ReadAll(resp.Body)
		return "", fmt.Errorf("metadata token HTTP %d: %s", resp.StatusCode, string(b))
	}
	var out struct {
		AccessToken string `json:"access_token"`
		ExpiresIn   int    `json:"expires_in"`
	}
	if err := json.NewDecoder(resp.Body).Decode(&out); err != nil {
		return "", err
	}
	tm.token = out.AccessToken
	ttl := time.Duration(out.ExpiresIn-120) * time.Second
	if ttl < 60*time.Second {
		ttl = 60 * time.Second
	}
	tm.expires = time.Now().Add(ttl)
	return tm.token, nil
}

type gcsObj struct {
	Name string
	Size int64
}

func matchFilters(name string, onlySubs, exclSubs []string) bool {
	if len(onlySubs) > 0 {
		matched := false
		for _, s := range onlySubs {
			if s != "" && strings.Contains(name, s) {
				matched = true
				break
			}
		}
		if !matched {
			return false
		}
	}
	for _, s := range exclSubs {
		if s != "" && strings.Contains(name, s) {
			return false
		}
	}
	return true
}

func splitCSV(s string) []string {
	if strings.TrimSpace(s) == "" {
		return nil
	}
	parts := strings.Split(s, ",")
	var out []string
	for _, p := range parts {
		if t := strings.TrimSpace(p); t != "" {
			out = append(out, t)
		}
	}
	return out
}

func listObjects(client *http.Client, tm *tokenMgr, bucket, prefix, suffix string, onlySubs, exclSubs []string) ([]gcsObj, error) {
	var all []gcsObj
	pageToken := ""
	for {
		tok, err := tm.get()
		if err != nil {
			return nil, err
		}
		q := url.Values{}
		q.Set("fields", "nextPageToken,items(name,size)")
		if prefix != "" {
			q.Set("prefix", prefix)
		}
		if pageToken != "" {
			q.Set("pageToken", pageToken)
		}
		u := fmt.Sprintf("https://storage.googleapis.com/storage/v1/b/%s/o?%s", url.PathEscape(bucket), q.Encode())
		req, _ := http.NewRequest("GET", u, nil)
		req.Header.Set("Authorization", "Bearer "+tok)
		resp, err := client.Do(req)
		if err != nil {
			return nil, err
		}
		body, _ := io.ReadAll(resp.Body)
		resp.Body.Close()
		if resp.StatusCode != 200 {
			return nil, fmt.Errorf("list %s HTTP %d: %s", bucket, resp.StatusCode, string(body))
		}
		var page struct {
			NextPageToken string `json:"nextPageToken"`
			Items         []struct {
				Name string `json:"name"`
				Size string `json:"size"`
			} `json:"items"`
		}
		if err := json.Unmarshal(body, &page); err != nil {
			return nil, err
		}
		for _, it := range page.Items {
			if prefix == "" && strings.Contains(it.Name, "/") {
				continue
			}
			if suffix != "" && !strings.HasSuffix(it.Name, suffix) {
				continue
			}
			if !matchFilters(it.Name, onlySubs, exclSubs) {
				continue
			}
			sz, err := strconv.ParseInt(it.Size, 10, 64)
			if err != nil || sz <= 0 {
				continue
			}
			all = append(all, gcsObj{Name: it.Name, Size: sz})
		}
		if page.NextPageToken == "" {
			break
		}
		pageToken = page.NextPageToken
	}
	return all, nil
}

type job struct {
	bucket string
	obj    string
	file   *os.File
	start  int64
	end    int64 // inclusive
}

func fetchChunkGRPC(ctx context.Context, grpcClient *storage.Client, j job, buf []byte) (int64, error) {
	length := j.end - j.start + 1
	cctx, cancel := context.WithTimeout(ctx, 120*time.Second)
	defer cancel()
	rc, err := grpcClient.Bucket(j.bucket).Object(j.obj).NewRangeReader(cctx, j.start, length)
	if err != nil {
		return 0, err
	}
	defer rc.Close()

	curOff := j.start
	var got int64
	for {
		n, rerr := rc.Read(buf)
		if n > 0 {
			wn, werr := j.file.WriteAt(buf[:n], curOff)
			if werr != nil {
				return got, werr
			}
			if wn != n {
				return got, io.ErrShortWrite
			}
			curOff += int64(n)
			got += int64(n)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return got, rerr
		}
	}
	if got != length {
		return got, fmt.Errorf("short gRPC chunk %s [%d-%d]: got %d != %d", j.obj, j.start, j.end, got, length)
	}
	return got, nil
}

func fetchChunkHTTP(client *http.Client, tm *tokenMgr, j job, buf []byte) (int64, error) {
	tok, err := tm.get()
	if err != nil {
		return 0, err
	}
	u := fmt.Sprintf("https://storage.googleapis.com/storage/v1/b/%s/o/%s?alt=media",
		url.PathEscape(j.bucket), url.PathEscape(j.obj))
	req, _ := http.NewRequest("GET", u, nil)
	req.Header.Set("Authorization", "Bearer "+tok)
	req.Header.Set("Range", fmt.Sprintf("bytes=%d-%d", j.start, j.end))
	resp, err := client.Do(req)
	if err != nil {
		return 0, err
	}
	defer resp.Body.Close()
	if resp.StatusCode != 206 && resp.StatusCode != 200 {
		b, _ := io.ReadAll(io.LimitReader(resp.Body, 512))
		return 0, fmt.Errorf("HTTP %d on %s [%d-%d]: %s", resp.StatusCode, j.obj, j.start, j.end, string(b))
	}
	curOff := j.start
	expected := j.end - j.start + 1
	var got int64
	for {
		n, rerr := resp.Body.Read(buf)
		if n > 0 {
			wn, werr := j.file.WriteAt(buf[:n], curOff)
			if werr != nil {
				return got, werr
			}
			if wn != n {
				return got, io.ErrShortWrite
			}
			curOff += int64(n)
			got += int64(n)
		}
		if rerr == io.EOF {
			break
		}
		if rerr != nil {
			return got, rerr
		}
	}
	if got != expected {
		return got, fmt.Errorf("short HTTP chunk %s [%d-%d]: got %d != %d", j.obj, j.start, j.end, got, expected)
	}
	return got, nil
}

func main() {
	bucketFlag := flag.String("bucket", "", "GCS bucket name (with or without gs://)")
	prefixFlag := flag.String("prefix", "", "Optional object prefix")
	suffixFlag := flag.String("suffix", ".gguf", "Object suffix filter")
	onlyFlag := flag.String("only", "", "Optional comma-separated substrings to include")
	excludeFlag := flag.String("exclude", "", "Optional comma-separated substrings to exclude")
	destFlag := flag.String("dest", "/mnt/nvme/models", "Destination directory")
	workersFlag := flag.Int("workers", 64, "Number of concurrent range workers")
	chunkMBFlag := flag.Int("chunk-mb", 64, "Chunk size in MiB")
	transportFlag := flag.String("transport", "auto", "Transport: auto (gRPC DirectPath -> HTTP fallback), grpc, or http")
	grpcPoolFlag := flag.Int("grpc-pool", 16, "gRPC DirectPath connection pool size")
	flag.Parse()

	bucket := strings.TrimPrefix(strings.TrimSpace(*bucketFlag), "gs://")
	bucket = strings.TrimSuffix(bucket, "/")
	if bucket == "" {
		fmt.Fprintln(os.Stderr, "ERROR: -bucket is required")
		os.Exit(2)
	}
	if err := os.MkdirAll(*destFlag, 0o755); err != nil {
		fmt.Fprintf(os.Stderr, "ERROR mkdir %s: %v\n", *destFlag, err)
		os.Exit(1)
	}

	// Ensure DirectPath xDS is explicitly enabled for gRPC client
	_ = os.Setenv("GOOGLE_CLOUD_ENABLE_DIRECT_PATH_XDS", "true")

	tr := &http.Transport{
		Proxy: http.ProxyFromEnvironment,
		DialContext: (&net.Dialer{
			Timeout:   15 * time.Second,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		ForceAttemptHTTP2:   false,
		TLSNextProto:        make(map[string]func(authority string, c *tls.Conn) http.RoundTripper),
		MaxIdleConns:        *workersFlag * 2,
		MaxIdleConnsPerHost: *workersFlag * 2,
		MaxConnsPerHost:     *workersFlag * 2,
		IdleConnTimeout:     90 * time.Second,
		ReadBufferSize:      1 << 20,
		WriteBufferSize:     256 << 10,
		DisableCompression:  true,
	}
	httpClient := &http.Client{Transport: tr, Timeout: 180 * time.Second}
	metaClient := &http.Client{Timeout: 10 * time.Second}
	tm := &tokenMgr{client: metaClient}

	objs, err := listObjects(httpClient, tm, bucket, *prefixFlag, *suffixFlag, splitCSV(*onlyFlag), splitCSV(*excludeFlag))
	if err != nil {
		fmt.Fprintf(os.Stderr, "ERROR listing gs://%s: %v\n", bucket, err)
		os.Exit(1)
	}
	if len(objs) == 0 {
		fmt.Fprintf(os.Stderr, "ERROR: no matching objects in gs://%s\n", bucket)
		os.Exit(1)
	}

	chunkBytes := int64(*chunkMBFlag) * 1024 * 1024
	var perFileJobs [][]job
	var openFiles []*os.File
	var tempRenames [][2]string
	var totalBytes int64

	for _, o := range objs {
		base := filepath.Base(o.Name)
		finalPath := filepath.Join(*destFlag, base)
		if st, err := os.Stat(finalPath); err == nil && st.Size() == o.Size {
			fmt.Printf("[gcs-fast-pull] SKIP existing (%d B): %s\n", o.Size, base)
			continue
		}
		tmpPath := finalPath + ".part"
		f, err := os.OpenFile(tmpPath, os.O_CREATE|os.O_RDWR|os.O_TRUNC, 0o644)
		if err != nil {
			fmt.Fprintf(os.Stderr, "ERROR open %s: %v\n", tmpPath, err)
			os.Exit(1)
		}
		if err := f.Truncate(o.Size); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR truncate %s: %v\n", tmpPath, err)
			os.Exit(1)
		}
		openFiles = append(openFiles, f)
		tempRenames = append(tempRenames, [2]string{tmpPath, finalPath})
		totalBytes += o.Size

		var fj []job
		for off := int64(0); off < o.Size; off += chunkBytes {
			end := off + chunkBytes - 1
			if end >= o.Size {
				end = o.Size - 1
			}
			fj = append(fj, job{bucket: bucket, obj: o.Name, file: f, start: off, end: end})
		}
		perFileJobs = append(perFileJobs, fj)
	}

	// Round-robin interleave chunks across all shards so workers hit ALL GCS objects simultaneously
	var jobs []job
	for idx := 0; ; idx++ {
		added := false
		for _, fj := range perFileJobs {
			if idx < len(fj) {
				jobs = append(jobs, fj[idx])
				added = true
			}
		}
		if !added {
			break
		}
	}

	if len(jobs) == 0 {
		fmt.Println("[gcs-fast-pull] All files already present and verified (0s).")
		return
	}

	ctx := context.Background()
	var grpcClient *storage.Client
	useGRPC := false
	mode := strings.ToLower(strings.TrimSpace(*transportFlag))
	if mode == "auto" || mode == "grpc" {
		pctx, pcancel := context.WithTimeout(ctx, 15*time.Second)
		gc, gerr := storage.NewGRPCClient(
			ctx,
			option.WithGRPCConnectionPool(*grpcPoolFlag),
			storage.WithDisabledClientMetrics(),
		)
		if gerr != nil {
			pcancel()
			fmt.Printf("[gcs-fast-pull] gRPC client init failed (%v) -> falling back to HTTP/1.1\n", gerr)
			if mode == "grpc" {
				os.Exit(1)
			}
		} else {
			// Probe 64 KiB read from first object to verify gRPC DirectPath works on this VM
			probeLen := int64(65536)
			if objs[0].Size < probeLen {
				probeLen = objs[0].Size
			}
			rc, rerr := gc.Bucket(bucket).Object(objs[0].Name).NewRangeReader(pctx, 0, probeLen)
			if rerr == nil {
				_, rerr = io.Copy(io.Discard, rc)
				_ = rc.Close()
			}
			pcancel()
			if rerr != nil {
				fmt.Printf("[gcs-fast-pull] gRPC DirectPath probe failed (%v) -> falling back to HTTP/1.1\n", rerr)
				_ = gc.Close()
				if mode == "grpc" {
					os.Exit(1)
				}
			} else {
				grpcClient = gc
				useGRPC = true
				defer grpcClient.Close()
			}
		}
	}

	t0 := time.Now()
	transportLabel := "HTTP/1.1"
	if useGRPC {
		transportLabel = fmt.Sprintf("gRPC DirectPath (pool=%d)", *grpcPoolFlag)
	}
	fmt.Printf("[gcs-fast-pull] v3 [%s] Pulling %.2f GiB across %d chunks with %d workers from gs://%s -> %s\n",
		transportLabel, float64(totalBytes)/(1<<30), len(jobs), *workersFlag, bucket, *destFlag)

	jobCh := make(chan job, len(jobs))
	for _, j := range jobs {
		jobCh <- j
	}
	close(jobCh)

	var doneBytes atomic.Int64
	var grpcChunks atomic.Int64
	var httpChunks atomic.Int64
	var firstErr atomic.Value
	stopProg := make(chan struct{})
	go func() {
		tk := time.NewTicker(10 * time.Second)
		defer tk.Stop()
		for {
			select {
			case <-tk.C:
				db := doneBytes.Load()
				dt := time.Since(t0).Seconds()
				if dt > 0 {
					fmt.Printf("[gcs-fast-pull] %.1f / %.1f GiB (%.1f%%) @ %.2f GiB/s [grpc=%d http=%d]\n",
						float64(db)/(1<<30), float64(totalBytes)/(1<<30),
						100.0*float64(db)/float64(totalBytes),
						(float64(db)/(1<<30))/dt, grpcChunks.Load(), httpChunks.Load())
				}
			case <-stopProg:
				return
			}
		}
	}()

	var wg sync.WaitGroup
	nWorkers := *workersFlag
	if nWorkers > len(jobs) {
		nWorkers = len(jobs)
	}
	for w := 0; w < nWorkers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			buf := make([]byte, 4*1024*1024)
			for j := range jobCh {
				if firstErr.Load() != nil {
					return
				}
				var lastErr error
				for attempt := 1; attempt <= 5; attempt++ {
					var got int64
					var err error
					if useGRPC && attempt <= 3 {
						got, err = fetchChunkGRPC(ctx, grpcClient, j, buf)
						if err == nil {
							doneBytes.Add(got)
							grpcChunks.Add(1)
							lastErr = nil
							break
						}
					} else {
						got, err = fetchChunkHTTP(httpClient, tm, j, buf)
						if err == nil {
							doneBytes.Add(got)
							httpChunks.Add(1)
							lastErr = nil
							break
						}
					}
					lastErr = err
					time.Sleep(time.Duration(attempt) * time.Second)
				}
				if lastErr != nil {
					firstErr.CompareAndSwap(nil, lastErr)
					return
				}
			}
		}()
	}
	wg.Wait()
	close(stopProg)

	for _, f := range openFiles {
		_ = f.Close()
	}
	if e := firstErr.Load(); e != nil {
		for _, pair := range tempRenames {
			_ = os.Remove(pair[0])
		}
		fmt.Fprintf(os.Stderr, "ERROR download failed: %v\n", e)
		os.Exit(1)
	}
	for _, pair := range tempRenames {
		if err := os.Rename(pair[0], pair[1]); err != nil {
			fmt.Fprintf(os.Stderr, "ERROR rename %s -> %s: %v\n", pair[0], pair[1], err)
			os.Exit(1)
		}
	}
	dt := time.Since(t0).Seconds()
	fmt.Printf("[gcs-fast-pull] DONE %.2f GiB in %.1fs (avg %.2f GiB/s, grpc=%d, http=%d)!\n",
		float64(totalBytes)/(1<<30), dt, (float64(totalBytes)/(1<<30))/dt, grpcChunks.Load(), httpChunks.Load())
}
