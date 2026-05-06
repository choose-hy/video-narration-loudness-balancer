param(
  [string]$RepoName = "video-narration-loudness-balancer"
)

$ErrorActionPreference = "Stop"
$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root

$Username = Read-Host "GitHub username or organization"
if ([string]::IsNullOrWhiteSpace($Username)) {
  throw "GitHub username is required."
}

if (-not (Test-Path ".git")) {
  Write-Host "No local .git directory found. Initializing this project as an independent repository."
  git init -b main
}

git status
python scripts/check_repo_ready.py
if ($LASTEXITCODE -ne 0) {
  throw "Repository readiness checks failed."
}

$origin = git remote get-url origin 2>$null
if ($LASTEXITCODE -eq 0 -and $origin) {
  Write-Host "Existing origin: $origin"
  $confirm = Read-Host "Use existing origin? Type yes to continue"
  if ($confirm -ne "yes") {
    throw "Aborted."
  }
}

git add .
git commit -m "chore: prepare v0.1.0-alpha public release"

if (Get-Command gh -ErrorAction SilentlyContinue) {
  gh auth status
  if (-not $origin) {
    gh repo create "$Username/$RepoName" --public --source=. --remote=origin --push
  } else {
    git push -u origin HEAD
  }
} else {
  Write-Host "gh CLI not found. Create https://github.com/$Username/$RepoName manually, then run:"
  Write-Host "git remote add origin https://github.com/$Username/$RepoName.git"
  Write-Host "git push -u origin HEAD"
}

git tag v0.1.0-alpha
git push origin v0.1.0-alpha
