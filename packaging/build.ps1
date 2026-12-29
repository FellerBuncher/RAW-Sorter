# Builds dist\RAWSorter-Setup.exe: the app with Python and everything it needs, plus an installer.
# Used by GitHub Actions; run it yourself with:  powershell -ExecutionPolicy Bypass -File packaging\build.ps1
$ErrorActionPreference = "Stop"
Set-Location (Split-Path $PSScriptRoot)
$version = python -c "import raw_sorter; print(raw_sorter.__version__)"
if ($LASTEXITCODE) { throw "Install the app first: python -m pip install -e .[dev]" }

python packaging\make_icon.py packaging\icon.ico
if ($LASTEXITCODE) { throw "Could not draw the icon" }

python -m PyInstaller --noconfirm --clean --windowed --name RAWSorter --icon packaging/icon.ico `
    --collect-all rawpy --collect-data cv2 --add-data "raw_sorter/models:raw_sorter/models" packaging/launcher.py
if ($LASTEXITCODE) { throw "PyInstaller failed" }

# Parts of the libraries that the app never uses: video, the C version of ONNX Runtime (the Python one is complete),
# software OpenGL, translations of Qt, AVIF.
$inside = "dist\RAWSorter\_internal"
foreach ($part in "cv2\opencv_videoio_ffmpeg*.dll", "onnxruntime\capi\onnxruntime.dll", "PySide6\opengl32sw.dll",
        "PySide6\translations", "PIL\_avif*.pyd") {
    Remove-Item -Recurse -Force -ErrorAction Ignore "$inside\$part"
}

$iscc = "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
if (-not (Test-Path $iscc)) {
    if (-not (Get-Command choco -ErrorAction SilentlyContinue)) { throw "Inno Setup 6 is needed: https://jrsoftware.org/isdl.php" }
    choco install innosetup --no-progress -y
}
& $iscc /Qp "/DAppVersion=$version" packaging\installer.iss
if ($LASTEXITCODE) { throw "Inno Setup failed" }
Write-Host "Built dist\RAWSorter-Setup.exe ($version)"
