package main

import (
	"fmt"
	"os/exec"
	"path/filepath"
	"syscall"
	"unsafe"
)

const uvName = "uv.exe"

func pythonPath(venv string) string {
	return filepath.Join(venv, "Scripts", "python.exe")
}

func configureChild(cmd *exec.Cmd) {
	const createNoWindow = 0x08000000
	cmd.SysProcAttr = &syscall.SysProcAttr{HideWindow: true, CreationFlags: createNoWindow}
}

func openBrowser(address string) {
	shell := syscall.NewLazyDLL("shell32.dll").NewProc("ShellExecuteW")
	open, _ := syscall.UTF16PtrFromString("open")
	target, _ := syscall.UTF16PtrFromString(address)
	code, _, _ := shell.Call(0, uintptr(unsafe.Pointer(open)), uintptr(unsafe.Pointer(target)), 0, 0, 1)
	if code <= 32 {
		showError(fmt.Sprintf("请在浏览器中打开 %s", address))
	}
}

func showError(message string) {
	box := syscall.NewLazyDLL("user32.dll").NewProc("MessageBoxW")
	text, _ := syscall.UTF16PtrFromString(message)
	title, _ := syscall.UTF16PtrFromString("神经网络实验室")
	box.Call(0, uintptr(unsafe.Pointer(text)), uintptr(unsafe.Pointer(title)), 0x10)
}
