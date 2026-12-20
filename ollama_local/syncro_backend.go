package server

import (
	"bytes"
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log/slog"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"path/filepath"
	"regexp"
	"time"

	"github.com/gin-gonic/gin"
	"github.com/ollama/ollama/api"
)

var syncroModelName = regexp.MustCompile(`^syncro-[0-9a-f]{10}(:latest)?$`)

type syncroBackend struct {
	client *http.Client
	proxy  *httputil.ReverseProxy
}

func newSyncroBackend() (*syncroBackend, error) {
	socket := os.Getenv("OLLAMA_SYNCRO_SOCKET")
	if socket == "" {
		return nil, nil
	}
	if !filepath.IsAbs(socket) {
		return nil, fmt.Errorf("OLLAMA_SYNCRO_SOCKET must be an absolute path")
	}
	dialer := &net.Dialer{Timeout: 2 * time.Second}
	transport := &http.Transport{
		DialContext: func(ctx context.Context, _, _ string) (net.Conn, error) {
			return dialer.DialContext(ctx, "unix", socket)
		},
		ResponseHeaderTimeout: 0, // A model can take time to load on CPU.
	}
	proxy := &httputil.ReverseProxy{
		Transport: transport,
		Rewrite: func(req *httputil.ProxyRequest) {
			req.SetURL(&url.URL{Scheme: "http", Host: "localhost"})
			req.Out.Header.Del("Authorization")
		},
		FlushInterval: -1,
		ErrorHandler: func(w http.ResponseWriter, _ *http.Request, err error) {
			slog.Warn("Syncro inference backend unavailable", "error", err)
			w.Header().Set("Content-Type", "application/json")
			w.WriteHeader(http.StatusBadGateway)
			fmt.Fprintln(w, `{"error":"Syncro inference backend unavailable"}`)
		},
	}
	return &syncroBackend{
		client: &http.Client{Transport: transport, Timeout: 3 * time.Second},
		proxy:  proxy,
	}, nil
}

func (backend *syncroBackend) handle(c *gin.Context) {
	if backend == nil || c.Request.Method != http.MethodPost {
		return
	}
	switch c.Request.URL.Path {
	case "/api/show", "/api/chat", "/api/generate", "/v1/chat/completions", "/v1/completions":
	default:
		return
	}

	// Copy only what the decoder reads; unrelated Ollama requests retain their entire body.
	body := c.Request.Body
	var prefix bytes.Buffer
	decoder := json.NewDecoder(io.TeeReader(body, &prefix))
	var fields struct {
		Model string `json:"model"`
		Name  string `json:"name"`
	}
	err := decoder.Decode(&fields)
	c.Request.Body = struct {
		io.Reader
		io.Closer
	}{Reader: io.MultiReader(&prefix, body), Closer: body}
	if err != nil {
		return
	}
	name := fields.Model
	if name == "" && c.Request.URL.Path == "/api/show" {
		name = fields.Name
	}
	if syncroModelName.MatchString(name) {
		c.Abort()
		backend.proxy.ServeHTTP(c.Writer, c.Request)
	}
}

func (backend *syncroBackend) list(ctx context.Context, path string, target any) {
	if backend == nil {
		return
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, "http://localhost"+path, nil)
	if err != nil {
		slog.Warn("invalid Syncro catalogue request", "error", err)
		return
	}
	resp, err := backend.client.Do(req)
	if err != nil {
		slog.Warn("Syncro catalogue unavailable", "error", err)
		return
	}
	defer resp.Body.Close()
	if resp.StatusCode != http.StatusOK {
		slog.Warn("Syncro catalogue returned an error", "status", resp.StatusCode)
		return
	}
	if err := json.NewDecoder(resp.Body).Decode(target); err != nil {
		slog.Warn("invalid Syncro catalogue response", "error", err)
	}
}

func (backend *syncroBackend) models(ctx context.Context) []api.ListModelResponse {
	var models api.ListResponse
	backend.list(ctx, "/api/tags", &models)
	return models.Models
}

func (backend *syncroBackend) loaded(ctx context.Context) []api.ProcessModelResponse {
	var models api.ProcessResponse
	backend.list(ctx, "/api/ps", &models)
	return models.Models
}
