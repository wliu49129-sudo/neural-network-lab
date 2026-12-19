package main

import (
	"log"
	"os/exec"
	"path/filepath"
)

const uvName = "uv"

func pythonPath(venv string) string {
	return filepath.Join(venv, "bin", "python")
}

func configureChild(_ *exec.Cmd) {}

func openBrowser(address string) {
	for _, args := range [][]string{{"xdg-open", address}, {"gio", "open", address}} {
		command := exec.Command(args[0], args[1:]...)
		if err := command.Start(); err == nil {
			go command.Wait()
			return
		}
	}
	showError("请在浏览器中打开 " + address)
}

func showError(message string) {
	log.Print(message)
	if _, err := exec.LookPath("zenity"); err == nil {
		exec.Command("zenity", "--error", "--no-markup", "--title=神经网络实验室", "--text="+message).Run()
	}
}
