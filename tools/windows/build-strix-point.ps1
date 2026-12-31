<#
Builds Gufo for Strix Point and Gorgon Point (Radeon 890M and 880M, gfx1150) on Windows and packs a ZIP.

  powershell -ExecutionPolicy Bypass -File tools\windows\build-strix-point.ps1 -Work D:\gufo-build

Needs Visual Studio 2022 with "Desktop development with C++", Git, Python 3 and Rust from rustup.
Downloads and Cargo's crates stay in -Work (about 20 GB), the compiled files in build\windows-gfx1150 of this checkout.
The SDK and Perl archives are checked by sha256; vcpkg and LLVM are fixed commits, vcpkg checks its own downloads and
Cargo those of Cargo.lock.
Run it again after an interruption: finished steps are skipped.
Compilers write the paths of source files into the program. Use short, neutral folders for -Work and this checkout.
#>
param(
  [Parameter(Mandatory)][string]$Work,
  [string]$Extensions = 'qwen4_35b_a3b',   # semicolon list, or * for every model (takes far longer)
  [int]$Jobs = 3,                          # parallel compilers; each device compile takes 1 to 2 GB of memory
  [string]$Python = 'python',
  [string]$RustBin = ''                    # folder with rustc.exe and cargo.exe; default: asked from rustup
)
$ErrorActionPreference = 'Stop'; $ProgressPreference = 'SilentlyContinue'
$src = (Resolve-Path "$PSScriptRoot\..\..").Path
if ("$Work$src" -match '\s') { throw 'the paths of -Work and of this checkout must not contain spaces' }
foreach ($x in 'git.exe', 'curl.exe', 'tar.exe', $Python) { if (!(Get-Command $x -ErrorAction Ignore)) { throw "$x was not found" } }
$null = New-Item -ItemType Directory -Force $Work, "$Work\dl", "$Work\vcpkg-cache"; $Work = (Resolve-Path $Work).Path
# A path under C:\Users would put the person's name into the ZIP. Say so now, not in the scan after the whole build.
$person = "Users[\\/]+$([regex]::Escape((Split-Path $env:USERPROFILE -Leaf)))(?![\w.-])"
if ("$Work|$src" -match $person) { throw "-Work and this checkout must not be under $env:USERPROFILE" }
(Get-Process -Id $PID).PriorityClass = 'Idle'   # the compilers inherit it, so the machine stays usable
$build = "$src\build\windows-gfx1150"; $sdk = "$Work\sdk"   # not the preset's folder, whose cache may name another SDK and GPU
$cmake = '4.5.1'; $vcpkg = '8e3f3fc6a0705eb7777a9cad1260ca1daf317370'   # this vcpkg commit fetches this CMake
$llvm = '3b5b5c1ec4a3095ab096dd780e84d7ab81f3d7ff'   # llvmorg-18.1.8, the one of .github/workflows/windows-build.yml

# Runs a program and stops on a bad exit code, also when it cannot start. Native programs may write to stderr without having failed.
function Run([string]$What, [scriptblock]$Do) {
  Write-Host "$(Get-Date -Format HH:mm:ss) $What"
  $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'; $global:LASTEXITCODE = 1; & $Do 2>&1 | ForEach-Object { "$_" }; $rc = $LASTEXITCODE; $ErrorActionPreference = $old
  if ($rc) { throw "$What failed with code $rc" }
}
function Fetch([string]$Url, [string]$Sha256) {
  $file = "$Work\dl\$(Split-Path $Url -Leaf)"
  if ((Test-Path $file) -and (Get-FileHash $file).Hash -eq $Sha256) { return $file }
  Run "download $(Split-Path $Url -Leaf)" { curl.exe -q -fSL --proto '=https' --retry 5 --retry-all-errors -C - --no-progress-meter -o "$file.part" $Url } | Out-Host
  if ((Get-FileHash "$file.part").Hash -ne $Sha256) { Remove-Item "$file.part"; throw "$Url does not match its sha256" }
  Move-Item "$file.part" $file -Force; $file
}
# Unpacks an archive into a folder of its own. The marker holds the archive's sha256, so an interrupted or older one is done again.
function Unpack([string]$Url, [string]$Sha256, [string]$To) {
  if ((Test-Path "$To.ok") -and "$(Get-Content "$To.ok" -Raw)".Trim() -eq $Sha256) { return }
  $a = Fetch $Url $Sha256
  if (Test-Path $To) { Remove-Item $To -Recurse -Force }
  $null = New-Item -ItemType Directory $To; Run "unpack $(Split-Path $Url -Leaf)" { tar.exe -xf $a -C $To }; Set-Content -Encoding ascii "$To.ok" $Sha256
}

# AMD publishes no checksum for the SDK; this is the archive of 2026-12-31. XRT's value is the one of BUILD-WINDOWS.md.
Unpack 'https://stable.repo.amd.com/rocm/core/tarball/therock-dist-windows-gfx1150-10.1.0.tar.gz' 'b58d79a319b1267940c8b6397b3d6d714698ed8c74e1f61175ae247a3c2abbc8' $sdk
Unpack 'https://github.com/Xilinx/XRT/releases/download/2.21.75/xrt_windows_sdk.zip' 'ccc244c2c423588972ade76142cdc01049477aaa39a35be97e782b97eb7c5295' "$Work\xrt"
if (!(Test-Path "$Work\vcpkg\.git")) { Run 'clone vcpkg' { git clone -q https://github.com/microsoft/vcpkg.git "$Work\vcpkg" } }
if ((git -C "$Work\vcpkg" rev-parse HEAD) -ne $vcpkg) {
  Run 'choose the vcpkg commit' { git -C "$Work\vcpkg" checkout -q $vcpkg }; Remove-Item "$Work\vcpkg\vcpkg.exe" -ErrorAction Ignore
}
if (!(Test-Path "$Work\vcpkg\vcpkg.exe")) { Run 'bootstrap vcpkg' { & "$Work\vcpkg\bootstrap-vcpkg.bat" -disableMetrics } }
$cm = "$Work\vcpkg\downloads\tools\cmake-$cmake-windows\cmake-$cmake-windows-x86_64\bin"
if (!(Test-Path "$cm\cmake.exe")) { Run 'fetch CMake' { & "$Work\vcpkg\vcpkg.exe" fetch cmake } }
if (!(Test-Path "$cm\cmake.exe")) { throw "vcpkg fetched another CMake than ${cmake}: set `$cmake to it" }
if (!$RustBin) { Push-Location $src; $RustBin = Split-Path (rustup which rustc); Pop-Location }

# vs-env.cmd loads Visual Studio's variables, which name its own vcpkg and put its CMake first. That CMake (3.30)
# stops on HIP with "MSVC compiler version not detected properly". The rustc.exe of rustup's proxies does not start
# from there either, so the toolchain's own folder goes first.
$run = "$Work\run.cmd"
@"
@echo off
cd /d "$src"
call tools\windows\vs-env.cmd ver >nul || exit /b 1
set "VCPKG_ROOT=$Work\vcpkg"
set "PATH=$cm;$RustBin;%PATH%"
%*
"@ | Set-Content -Encoding ascii $run
$env:HIP_PATH = $sdk; $env:VCPKG_DEFAULT_BINARY_CACHE = "$Work\vcpkg-cache"; $env:VCPKG_DISABLE_METRICS = '1'
$env:CARGO_HOME = "$Work\cargo"   # by default crates are compiled under C:\Users\<name>, and that path ends up in gufo.exe
$redist = (cmd.exe /c $run set VCToolsRedistDir) -replace '^VCToolsRedistDir=', ''
$crt = Get-ChildItem "$redist\x64\Microsoft.VC*.CRT" -Directory -ErrorAction Ignore | Select-Object -Last 1
if (!$crt) { throw "Visual Studio's C++ runtime files were not found under '$redist'" }
$revision = git -C $src rev-parse HEAD; $version = (Get-Content "$src\version.txt" -Raw).Trim()
if (git -C $src status --porcelain --untracked-files=no) { $revision += '-changed' }

Run 'patch the SDK headers' { & $Python "$src\tools\windows\patch_sdk_math.py" $sdk }
# Some models use OpenMP, and Visual Studio's LLVM OpenMP DLL must not be redistributed: build the upstream one, as the release does.
# Its build needs a complete Perl, which Git's is not. This is the archive vcpkg would fetch later, unpacked where vcpkg looks for it.
$perl = "$Work\vcpkg\downloads\tools\perl\5.42.2.1"
Unpack 'https://github.com/StrawberryPerl/Perl-Dist-Strawberry/releases/download/SP_54221_64bit/strawberry-perl-5.42.2.1-64bit-portable.zip' '32d83be90cf04b807cfb9477482bc36302cdee6f5b04cf57e81adecbd8f07898' $perl
if (!(Test-Path "$Work\llvm\.git")) { Run 'clone LLVM' { git clone -q --filter=blob:none --no-checkout --depth 1 --branch llvmorg-18.1.8 https://github.com/llvm/llvm-project.git "$Work\llvm" } }
Run 'choose the OpenMP folders' { git -C "$Work\llvm" sparse-checkout set cmake llvm/cmake openmp }
Run 'choose the LLVM commit' { git -C "$Work\llvm" checkout -q $llvm }
$clang = "$sdk\lib\llvm\bin\clang-cl.exe" -replace '\\','/'; $omp = "$Work\openmp\runtime\src"
Run 'configure OpenMP' { cmd.exe /c $run cmake -S "$Work\llvm\openmp" -B "$Work\openmp" -G Ninja "-DPERL_EXECUTABLE=$($perl -replace '\\','/')/perl/bin/perl.exe" "-DCMAKE_C_COMPILER=$clang" "-DCMAKE_CXX_COMPILER=$clang" -DCMAKE_BUILD_TYPE=Release -DOPENMP_MSVC_NAME_SCHEME=ON -DOPENMP_ENABLE_LIBOMPTARGET=OFF -DLIBOMP_OMPT_SUPPORT=OFF }
Run 'compile OpenMP' { cmd.exe /c $run cmake --build "$Work\openmp" --parallel $Jobs --target omp ompimp }
Run 'configure' { cmd.exe /c $run cmake --preset windows-release -B $build -DBUILD_TESTING=OFF -DCMAKE_HIP_ARCHITECTURES=gfx1150 "-DGUFO_EXTENSIONS=$Extensions" "-DCMAKE_HIP_COMPILER_ROCM_ROOT=$($sdk -replace '\\','/')" -DOpenMP_CXX_LIB_NAMES=libomp "-DOpenMP_libomp_LIBRARY=$($omp -replace '\\','/')/libomp.lib" "-DOpenMP_CXX_INCLUDE_DIR=$($omp -replace '\\','/')" "-DXRT_DIR=$($Work -replace '\\','/')/xrt/xrt_sdk/xrt/share/cmake/XRT" "-DGUFO_RELEASE_VERSION=$version" "-DGUFO_REVISION=$revision" }
Run 'compile' { cmd.exe /c $run cmake --build $build --parallel $Jobs --target gufo }

# Pack: the program, the DLLs it needs, AMD's kernel files and every licence text.
$name = "gufo-v$version-g$($revision.Substring(0, 7))-windows-x86_64-gfx1150"; $stage = "$Work\stage"; $out = "$Work\$name"
foreach ($d in $stage, $out) { if (Test-Path $d) { Remove-Item $d -Recurse -Force } }
Run 'install' { cmd.exe /c $run cmake --install $build --prefix $stage }
$null = New-Item -ItemType Directory $out; Copy-Item "$stage\bin\*" $out -Recurse; Copy-Item "$build\gufo.exe" $out -Force; Copy-Item "$stage\share" $out -Recurse
Remove-Item "$out\gufo.lib" -ErrorAction Ignore
$a = @("$src\tools\windows\stage_bundle.py", '--output', $out, '--source', $src, '--gufo', "$build\gufo.exe")
Get-ChildItem $out -File | Where-Object Extension -in '.exe', '.dll' | ForEach-Object { $a += '--root', $_.FullName }
foreach ($x in $out, $omp, "$sdk\bin", "$build\vcpkg_installed\x64-windows-release\bin", $build, $crt.FullName) { $a += '--search', $x }
Run 'collect the DLLs' { & $Python @a }
# With no optional library the staging tool writes an empty list, which the check below takes for a damaged one.
if ((Test-Path "$out\runtime-libraries.txt") -and !(Get-Item "$out\runtime-libraries.txt").Length) { Remove-Item "$out\runtime-libraries.txt" }
Run 'check the DLLs' { & $Python "$src\tools\windows\check_bundle.py" $out }
$lic = New-Item -ItemType Directory -Force "$out\share\licenses\sdk"
foreach ($p in 'amd_comgr', 'hipblas', 'hipblaslt', 'origami', 'rocblas', 'rocm-core', 'rocsolver') {
  $t = @(Get-ChildItem "$sdk\share\doc\$p" -File -ErrorAction Ignore | Where-Object Name -match '^(LICEN|NOTICE|COPYING|COPYRIGHT)')
  if (!$t) { throw "the SDK has no licence text for $p" }
  $t | ForEach-Object { Copy-Item $_.FullName "$lic\$p-$($_.Name)" }
}
foreach ($p in Get-ChildItem "$build\vcpkg_installed\x64-windows-release\share\*\copyright") { Copy-Item $p.FullName "$lic\$($p.Directory.Name)-copyright.txt" }
Copy-Item "$Work\xrt\xrt_sdk\xrt\license\LICENSE" "$lic\xrt-LICENSE.txt"
'XRT 2.21 Windows SDK, https://github.com/Xilinx/XRT/releases/tag/2.21.75, Apache-2.0. Gufo is linked against its headers and import library; xrt_coreutil.dll comes from the AMD NPU driver.' | Set-Content -Encoding ascii "$lic\xrt-version.txt"
if (Test-Path "$out\libomp140.x86_64.dll") {
  Copy-Item "$src\licenses\llvm-openmp.txt" "$lic\llvm-openmp-LICENSE.txt"
  "LLVM OpenMP 18.1.8, source: https://github.com/llvm/llvm-project/tree/$llvm/openmp; Apache-2.0 WITH LLVM-exception; built with OPENMP_MSVC_NAME_SCHEME=ON." | Set-Content -Encoding ascii "$lic\llvm-openmp-version.txt"
}
# Nothing in the ZIP may name the person who built it. The computer's name only gives a warning: it may be a word like AMD.
$latin = [Text.Encoding]::GetEncoding(28591)
foreach ($f in Get-ChildItem $out -Recurse -File) {
  $t = $latin.GetString([IO.File]::ReadAllBytes($f.FullName)) -replace "`0", ''   # without the zero bytes UTF-16 text reads like ASCII
  if ($t -match $person) { throw "$($f.Name) contains '$($Matches[0])'" }
  if ($t -match "(?<![\w-])$([regex]::Escape($env:COMPUTERNAME))(?![\w-])") { Write-Warning "$($f.Name) contains '$($Matches[0])', the name of this computer" }
}
$zip = "$Work\$name.zip"; if (Test-Path $zip) { Remove-Item $zip }
Run 'zip' { tar.exe -a -cf $zip -C $Work $name }
$sum = (Get-FileHash $zip).Hash.ToLower(); [IO.File]::WriteAllText("$zip.sha256", "$sum  $name.zip`n")   # one LF, so shasum -c reads it too
Write-Host "$(Get-Date -Format HH:mm:ss) done: $zip ($([int]((Get-Item $zip).Length / 1MB)) MB) sha256 $sum"
