# GitHub Publishing Guide

I publish my implementation, experimental configuration, English documentation, and selected result artifacts. I keep downloaded datasets, model checkpoints, descriptor arrays, third-party checkouts, and the Python environment local through `.gitignore`.

## Repository metadata

| GitHub field | Suggested value |
|---|---|
| Repository name | `occlusion-robust-vpr` |
| Description | `Occlusion-robust visual place recognition with MixVPR, controlled augmentation baselines, and clean-to-corrupted feature distillation.` |
| Visibility | Public, for sharing the project with potential supervisors |
| Website | Optional; leave blank unless a project website exists |
| Topics | `visual-place-recognition`, `knowledge-distillation`, `robustness`, `computer-vision`, `pytorch`, `mixvpr`, `image-retrieval` |

I use [README.md](README.md) as the landing page and [RESULTS.md](RESULTS.md) as the result summary. The headline is **+8.79 percentage points in Recall@1 under 50% synthetic occlusion**, relative to original-augmentation fine-tuning, averaged over three matched seeds. This is the combined augmentation-and-distillation benefit, not an 8.79% relative gain or the isolated distillation gain.

The README separates the September 2025 experience period from the actual October 2026 experiment verification. Source and dataset attribution remain in each stage's `SOURCES.md`.

## Create an empty GitHub repository

1. Sign in to GitHub and open **New repository**.
2. Enter the name and description above, then choose visibility.
3. Leave **Add a README**, **Add .gitignore**, and **Choose a license** unselected for this initial import. The local project already contains the README and ignore rules; no repository-wide license has been selected here.
4. Create the repository and copy its HTTPS URL. It will look like `https://github.com/YOUR_USERNAME/occlusion-robust-vpr.git`.

I retain upstream attribution and do not assign a new license to the upstream model or datasets. The pinned upstream license status is recorded in [Stage 1 sources](stage01_mixvpr_reproduction/SOURCES.md).

## First upload from the VS Code PowerShell terminal

Open a terminal at this project's root. Replace the name, email, and repository URL placeholders before running the commands. The local Git name is the commit author name, not necessarily the GitHub login. The email can be the exact GitHub-provided no-reply address shown under GitHub **Settings → Emails**.

```powershell
# Run from the project root, where README.md and .gitignore are located.
git --version
git init -b main

# Set identity for this repository only.
git config user.name "YOUR_NAME"
git config user.email "YOUR_GITHUB_EMAIL"

# Stage source, documentation, and the allowlisted small result artifacts.
git add .
git status --short
git diff --cached --stat
```

The staged list should contain source files, configuration, documentation, and selected final reports. It should exclude `.venv`, datasets, checkpoints, feature arrays, and dataset archives. The report exceptions in `.gitignore` intentionally include a few files under `outputs`.

```powershell
git commit -m "Add robust VPR experiments and results"
git remote add origin https://github.com/YOUR_USERNAME/occlusion-robust-vpr.git
git push -u origin main
```

Complete browser sign-in if Git Credential Manager prompts for it. Refresh the GitHub repository page after the push succeeds. I then add the topics through the repository's **About** settings. GitHub displays Markdown and image results directly; I download HTML reports and open them locally to view the rendered pages.

## Later updates

```powershell
git status
git add .
git diff --cached --stat
git commit -m "Update experiment documentation"
git push
```

This updates the current repository. It does not require another `git init` or `git remote add origin`.

## Common setup issues

- **Git is not recognized:** close and reopen the VS Code terminal after installing Git for Windows. In the current local setup, Git is installed at `D:\Git\cmd\git.exe`.
- **Author identity unknown:** set the local `user.name` and `user.email` shown above, then retry the commit.
- **Remote origin already exists:** inspect `git remote -v`; if it points to the wrong repository, use `git remote set-url origin YOUR_CORRECT_HTTPS_URL`.
- **Push rejected because the remote has commits:** the remote was likely initialized with a README or another file. Inspect the remote history before merging it; do not overwrite it with a force push.

## What the public result files contain

I include Stage 1 metrics, rankings and example reports; Stage 2 and Stage 3 comparison tables and plots; and the final saved audit/selection summaries. These artifacts show the reported results but do not contain every input required to rerun an audit. The [run guide](RUN_GUIDE.md) explains how to obtain the local data and reproduce the stages.

The public source does not depend on committing the virtual environment or the full datasets. The setup script fetches the pinned upstream source, and the download scripts fetch the public data and official checkpoint.

## Official references

- [Adding locally hosted code to GitHub](https://docs.github.com/en/migrations/importing-source-code/using-the-command-line-to-import-source-code/adding-locally-hosted-code-to-github)
- [About large files on GitHub](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-large-files-on-github)

GitHub blocks ordinary Git files larger than 100 MiB. I exclude large experimental assets instead of uploading the complete working directory.
