# Installs cvlib with a Python of its own; needs neither Python nor Node.js.
#   irm https://github.com/hyouka0904/cvlib/releases/latest/download/install.ps1 | iex
# Options of the installer (docs/en/guides/install.md) go into $env:CVLIB_OPTIONS, e.g. "--no-app --torch cpu".
& {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'  # the progress bar makes downloads slow
    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor 'Tls12'
    $releases = if ($env:CVLIB_RELEASES) { $env:CVLIB_RELEASES } else { 'https://github.com/hyouka0904/cvlib/releases' }
    $root = if ($env:CVLIB_INSTALL_DIR) { $env:CVLIB_INSTALL_DIR } else { Join-Path $env:LOCALAPPDATA 'cvlib' }
    if (-not [Environment]::Is64BitOperatingSystem) { throw 'PyTorch needs a 64-bit Windows' }
    $uv = Join-Path $root 'uv.exe'
    $tmp = Join-Path ([IO.Path]::GetTempPath()) ('cvlib-' + [Guid]::NewGuid())
    New-Item -ItemType Directory -Force $tmp, $root | Out-Null
    try {
        if (-not (Test-Path $uv)) {
            Write-Host '==> downloading uv (it manages the Python environment)'
            $name = 'uv-x86_64-pc-windows-msvc.zip'
            $from = "https://github.com/astral-sh/uv/releases/latest/download/$name"
            Invoke-WebRequest -UseBasicParsing $from -OutFile "$tmp\$name"
            Invoke-WebRequest -UseBasicParsing "$from.sha256" -OutFile "$tmp\$name.sha256"
            $want = ((Get-Content "$tmp\$name.sha256" -Raw) -split '\s+')[0]
            if ((Get-FileHash "$tmp\$name" -Algorithm SHA256).Hash -ne $want) { throw 'the download of uv is damaged; try again' }
            Expand-Archive "$tmp\$name" "$tmp\uv"
            Move-Item "$tmp\uv\uv.exe" $uv
        }
        $installer = $env:CVLIB_INSTALLER
        if (-not $installer) {
            $installer = "$tmp\installer.py"
            Invoke-WebRequest -UseBasicParsing "$releases/latest/download/installer.py" -OutFile $installer
        }
        $env:UV_PYTHON_INSTALL_DIR = Join-Path $root 'python'
        $env:UV_CACHE_DIR = Join-Path $root 'cache'
        $options = @("$env:CVLIB_OPTIONS" -split '\s+' | Where-Object { $_ })
        $ErrorActionPreference = 'Continue'  # what uv writes about its progress is not an error
        & $uv run --quiet --no-project --no-config --managed-python --python 3.12 $installer @options
        if ($LASTEXITCODE) { throw 'cvlib was not installed (see above)' }
    } finally {
        Remove-Item -Recurse -Force $tmp -ErrorAction SilentlyContinue
        Remove-Item Env:UV_PYTHON_INSTALL_DIR, Env:UV_CACHE_DIR -ErrorAction SilentlyContinue
    }
}
