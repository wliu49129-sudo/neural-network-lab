package main

import (
	"bufio"
	"context"
	_ "embed"
	"encoding/json"
	"flag"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strconv"
	"strings"
	"sync"
	"syscall"
	"time"
)

//go:embed progress.html
var progressPage []byte

const appID = "neural-network-lab"
const firstPort = 8765

type progress struct {
	App   string   `json:"app"`
	Phase string   `json:"phase"`
	Lines []string `json:"lines"`
}

type launcher struct {
	mu      sync.Mutex
	state   progress
	proxy   *httputil.ReverseProxy
	address string
	stop    context.CancelFunc
	log     *os.File
}

func (l *launcher) phase(message string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	l.state.Phase = message
}

func (l *launcher) line(message string) {
	l.mu.Lock()
	defer l.mu.Unlock()
	if len(l.state.Lines) == 16 {
		l.state.Lines = l.state.Lines[1:]
	}
	l.state.Lines = append(l.state.Lines, message)
	if l.log != nil {
		fmt.Fprintln(l.log, message)
	}
}

func (l *launcher) fail(err error) {
	l.line(err.Error())
	l.phase("error")
}

func (l *launcher) ServeHTTP(w http.ResponseWriter, r *http.Request) {
	if r.Host != l.address {
		http.Error(w, "Invalid host", http.StatusForbidden)
		return
	}
	if r.Method == http.MethodPost && r.Header.Get("Origin") != "http://"+l.address {
		http.Error(w, "Open the app from this computer", http.StatusForbidden)
		return
	}
	w.Header().Set("Cache-Control", "no-store")
	w.Header().Set("X-Content-Type-Options", "nosniff")
	w.Header().Set("Referrer-Policy", "no-referrer")
	switch {
	case r.Method == http.MethodGet && r.URL.Path == "/launcher/state":
		w.Header().Set("Content-Type", "application/json")
		l.mu.Lock()
		defer l.mu.Unlock()
		json.NewEncoder(w).Encode(l.state)
	case r.Method == http.MethodPost && r.URL.Path == "/launcher/stop":
		w.WriteHeader(http.StatusNoContent)
		l.stop()
	case r.Method == http.MethodGet && r.URL.Path == "/launcher/":
		w.Header().Set("Content-Type", "text/html; charset=utf-8")
		w.Header().Set("Content-Security-Policy", "default-src 'self'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; frame-ancestors 'none'; base-uri 'none'")
		w.Write(progressPage)
	default:
		l.mu.Lock()
		proxy := l.proxy
		l.mu.Unlock()
		if proxy != nil {
			w.Header().Set("X-Neural-Lab-Launcher", "1")
			proxy.ServeHTTP(w, r)
		} else if r.Method == http.MethodGet && (r.URL.Path == "/" || r.URL.Path == "/inference.html") {
			target := "/launcher/"
			if models := r.URL.Query().Get("models"); models != "" {
				target += "?" + url.Values{"models": {models}}.Encode()
			}
			http.Redirect(w, r, target, http.StatusSeeOther)
		} else {
			http.NotFound(w, r)
		}
	}
}

func reservePort() (net.Listener, string, error) {
	client := &http.Client{Timeout: 900 * time.Millisecond}
	for port := firstPort; port < firstPort+12; port++ {
		address := "127.0.0.1:" + strconv.Itoa(port)
		listener, err := net.Listen("tcp4", address)
		if err == nil {
			return listener, address, nil
		}
		response, err := client.Get("http://" + address + "/launcher/state")
		if err == nil {
			var state progress
			parseError := json.NewDecoder(io.LimitReader(response.Body, 64<<10)).Decode(&state)
			response.Body.Close()
			if response.StatusCode == http.StatusOK && parseError == nil && state.App == appID {
				return nil, address, nil
			}
		}
	}
	return nil, "", fmt.Errorf("端口 %d–%d 均被占用。请关闭占用这些端口的程序后重试", firstPort, firstPort+11)
}

func (l *launcher) run(ctx context.Context, root string) error {
	app := filepath.Join(root, "app")
	cache := filepath.Join(root, ".runtime")
	env := filepath.Join(cache, "venv")
	python := pythonPath(env)
	uv := filepath.Join(root, "tools", uvName)
	marker := filepath.Join(cache, "dependencies-v1")

	data, err := os.ReadFile(marker)
	_, pythonErr := os.Stat(python)
	if err != nil || string(data) != root || pythonErr != nil {
		l.line("正在准备 Python 3.12 运行环境。")
		if err := l.command(ctx, app, cache, uv, "venv", "--no-config", "--clear", "--managed-python", "--python", "3.12", env); err != nil {
			return err
		}
		l.line("正在安装 CPU 版 PyTorch 和图片处理依赖。")
		if err := l.command(ctx, app, cache, uv, "pip", "install", "--no-config", "--only-binary", ":all:", "--python", python,
			"--index-url", "https://download.pytorch.org/whl/cpu", "torch==2.11.0", "torchvision==0.26.0"); err != nil {
			return err
		}
		if err := l.command(ctx, app, cache, uv, "pip", "install", "--no-config", "--only-binary", ":all:", "--python", python,
			"--index-url", "https://pypi.org/simple", "ultralytics==8.4.216", "pillow==12.3.0", "numpy==2.5.2"); err != nil {
			return err
		}
		if err := os.WriteFile(marker, []byte(root), 0600); err != nil {
			return err
		}
	} else {
		l.line("已找到已安装的 Python 环境和依赖。")
	}
	l.line("正在检查并下载 11 个模型的权重。")
	if err := l.command(ctx, app, cache, python, "-u", "prepare_weights.py"); err != nil {
		return err
	}
	l.line("正在启动图片推理服务。")
	return l.runBackend(ctx, app, cache, python)
}

func child(ctx context.Context, app, cache, binary string, args ...string) *exec.Cmd {
	cmd := exec.CommandContext(ctx, binary, args...)
	cmd.Dir = app
	cmd.Env = append(os.Environ(),
		"UV_CACHE_DIR="+filepath.Join(cache, "downloads"),
		"UV_PYTHON_INSTALL_DIR="+filepath.Join(cache, "python"),
		"UV_PYTHON_DOWNLOADS=automatic",
		"UV_PYTHON_INSTALL_REGISTRY=0",
		"UV_NO_MODIFY_PATH=1",
		"UV_NO_PROGRESS=1",
		"PYTHONUTF8=1",
	)
	configureChild(cmd)
	return cmd
}

func (l *launcher) command(ctx context.Context, app, cache, binary string, args ...string) error {
	cmd := child(ctx, app, cache, binary, args...)
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return err
	}
	scanner := bufio.NewScanner(pipe)
	for scanner.Scan() {
		l.line(scanner.Text())
	}
	if err := cmd.Wait(); err != nil {
		return fmt.Errorf("%s 执行失败：%w。检查网络连接后，可停止启动器并重新双击", filepath.Base(binary), err)
	}
	return scanner.Err()
}

func (l *launcher) runBackend(ctx context.Context, app, cache, python string) error {
	cmd := child(ctx, app, cache, python, "-u", "inference_server.py", "--port", "0")
	pipe, err := cmd.StdoutPipe()
	if err != nil {
		return err
	}
	cmd.Stderr = cmd.Stdout
	if err := cmd.Start(); err != nil {
		return err
	}
	scanner := bufio.NewScanner(pipe)
	for scanner.Scan() {
		line := scanner.Text()
		l.line(line)
		const prefix = "Neural Network Lab listening at "
		if value, ok := strings.CutPrefix(line, prefix); ok {
			if target, err := url.Parse(value); err == nil && target.Scheme == "http" && target.Hostname() == "127.0.0.1" && target.Port() != "" {
				target.Path = ""
				proxy := httputil.NewSingleHostReverseProxy(target)
				proxy.FlushInterval = -1
				proxy.Director = func(r *http.Request) {
					r.URL.Scheme, r.URL.Host, r.Host = target.Scheme, target.Host, target.Host
					r.Header.Del("Origin") // Checked against the browser-facing origin above.
				}
				l.mu.Lock()
				l.proxy = proxy
				l.state.Phase = "ready"
				l.mu.Unlock()
			}
		}
	}
	l.mu.Lock()
	l.proxy = nil
	l.mu.Unlock()
	if err := cmd.Wait(); err != nil && ctx.Err() == nil {
		return fmt.Errorf("图片推理进程退出：%w。请检查下方日志", err)
	}
	if ctx.Err() == nil {
		return fmt.Errorf("图片推理服务已停止。请重新启动")
	}
	return nil
}

func main() {
	noBrowser := flag.Bool("no-browser", false, "do not launch the default browser")
	flag.Parse()
	origin, err := os.Executable()
	if err != nil {
		showError(err.Error())
		return
	}
	root := filepath.Dir(origin)
	listener, address, err := reservePort()
	if err != nil {
		showError(err.Error())
		return
	}
	page := "http://" + address + "/launcher/"
	if listener == nil {
		if !*noBrowser {
			openBrowser(page)
		}
		return
	}
	defer listener.Close()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt, syscall.SIGTERM)
	defer stop()
	l := &launcher{address: address, stop: stop, state: progress{App: appID, Phase: "preparing"}}
	server := &http.Server{Handler: l, ReadHeaderTimeout: 8 * time.Second, IdleTimeout: 45 * time.Second}
	go func() {
		if err := server.Serve(listener); err != nil && err != http.ErrServerClosed {
			log.Print(err)
			stop()
		}
	}()
	if !*noBrowser {
		openBrowser(page)
	}
	finished := make(chan struct{})
	go func() {
		defer close(finished)
		cache := filepath.Join(root, ".runtime")
		if err := os.MkdirAll(cache, 0700); err != nil {
			l.fail(err)
			return
		}
		file, err := os.Create(filepath.Join(cache, "startup.log"))
		if err != nil {
			l.fail(err)
			return
		}
		l.log = file
		defer file.Close()
		if err := l.run(ctx, root); err != nil && ctx.Err() == nil {
			l.fail(err)
		}
	}()
	<-ctx.Done()
	closing, cancel := context.WithTimeout(context.Background(), 3*time.Second)
	defer cancel()
	server.Shutdown(closing)
	select {
	case <-finished:
	case <-closing.Done():
	}
}
