function Install-MicroTuzka {
    $ErrorActionPreference = 'Continue'
    $repo = 'moravianlibrary/MicroTuzka'
    $pythonRequest = 'cpython-3.12-windows-x86_64-none'
    $docs = 'https://moravianlibrary.github.io/MicroTuzka'

    if ($env:MICROTUZKA_GPU -and ($env:MICROTUZKA_GPU -notin @('0', 'false', 'no'))) {
        Write-Host ''
        Write-Host 'MicroTuzka install failed: the GPU runtime installs on x86-64 Linux only. Clear MICROTUZKA_GPU for the CPU version.' -ForegroundColor Red
        Write-Host "Help: $docs/install/"
        throw 'MicroTuzka install failed.'
    }

    function Fail([string]$message) {
        Write-Host ''
        Write-Host "MicroTuzka install failed: $message" -ForegroundColor Red
        Write-Host "Help: $docs/troubleshooting/"
        throw 'MicroTuzka install failed.'
    }

    function Find-Uv {
        $cmd = Get-Command uv -ErrorAction SilentlyContinue
        if ($cmd) { return $cmd.Source }
        $dirs = @()
        if ($env:XDG_BIN_HOME) { $dirs += $env:XDG_BIN_HOME }
        $dirs += (Join-Path $env:USERPROFILE '.local\bin')
        if ($env:CARGO_HOME) { $dirs += (Join-Path $env:CARGO_HOME 'bin') }
        $dirs += (Join-Path $env:USERPROFILE '.cargo\bin')
        foreach ($dir in $dirs) {
            $candidate = Join-Path $dir 'uv.exe'
            if (Test-Path $candidate) { return $candidate }
        }
        return $null
    }

    function Get-LatestTag {
        $request = [System.Net.HttpWebRequest]::Create("https://github.com/$repo/releases/latest")
        $request.Method = 'HEAD'
        $request.AllowAutoRedirect = $false
        $request.UserAgent = 'MicroTuzka-installer'
        $response = $request.GetResponse()
        try { $location = $response.Headers['Location'] } finally { $response.Close() }
        if (-not $location) { return '' }
        return ($location -split '/')[-1]
    }

    [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

    $uv = Find-Uv
    if (-not $uv) {
        Write-Host 'Installing uv, the tool that installs MicroTuzka and its Python...'
        & powershell -NoProfile -ExecutionPolicy ByPass -Command 'irm https://astral.sh/uv/install.ps1 | iex'
        if ($LASTEXITCODE -ne 0) { Fail 'uv could not be installed.' }
        $uv = Find-Uv
        if (-not $uv) { Fail 'uv was installed but cannot be found. Open a new window and run this line again.' }
    }

    $tag = $env:MICROTUZKA_VERSION
    if (-not $tag) {
        try { $tag = Get-LatestTag } catch { Fail 'could not reach GitHub to find the latest MicroTuzka release.' }
    }
    if ($tag -notmatch '^v[0-9]') { Fail "could not find the latest MicroTuzka release (got '$tag')." }

    $bin = (& $uv tool dir --bin).Trim()
    $savedPath = $env:Path
    $env:Path = (($env:Path -split ';') | Where-Object { $_ -and ($_.TrimEnd('\') -ne $bin.TrimEnd('\')) }) -join ';'
    & $uv tool update-shell *> $null
    $env:Path = "$bin;$savedPath"

    Write-Host "Installing MicroTuzka $tag. This downloads about 150 megabytes and takes a minute or two..."
    & $uv tool install --force --python $pythonRequest "https://github.com/$repo/archive/refs/tags/$tag.zip"
    if ($LASTEXITCODE -ne 0) { Fail "uv could not install MicroTuzka $tag." }

    & (Join-Path $bin 'microtuzka.exe') --version *> $null
    if ($LASTEXITCODE -ne 0) { Fail 'MicroTuzka was installed but does not start.' }

    Write-Host ''
    Write-Host "MicroTuzka $tag is installed." -ForegroundColor Green
    Write-Host 'Close this window, open a new one, and type:  microtuzka scan.jpg --out-dir results'
}

try {
    Install-MicroTuzka
} catch {
    if ($_.Exception.Message -ne 'MicroTuzka install failed.') { throw }
}
