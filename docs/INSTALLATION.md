# Installation and Setup Guide

This guide details how to set up the development environment from scratch, clone the repository, and configure the project.

## Part 1: Setting Up Your Environment

Before you can run any scripts, you need to install four essential tools.

### 1. An IDE like VS Code
Download and install from [code.visualstudio.com](https://code.visualstudio.com/).

### 2. Python
Make sure Python 3 is installed. You can verify by typing `python3 --version` in your terminal.

### 3. Git
Install via your package manager (e.g., `sudo apt install git` on Debian/Ubuntu).

### 4. uv
Install via your terminal:
```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

---

## Part 2: Getting the Code

1. Open a terminal and move to your workspace directory.
2. Run this command (replacing `<REPO_URL>` with the actual link provided to you):
   ```bash
   git clone <REPO_URL>
   cd <PROJECT_FOLDER_NAME>
   ```

---

## Part 3: Getting the Code for This Project (pressmint)

Once you have followed the generic instructions in Part 2, here is the specific command to download this particular project:

```bash
git clone https://github.com/your-username/pressmint.git
cd pressmint
```

---

## Part 4: Installing Dependencies (uv sync)

This project uses `uv` for python dependency and virtual environment management.

1. Install the project dependencies and set up the virtual environment by running:
   ```bash
   uv sync
   ```
2. To run the Exploratory Data Analysis (EDA):
   - **In an IDE (e.g., VS Code)**:
     1. Ensure the Jupytext files are synchronized:
        ```bash
        uv run jupytext --sync notebooks/eda.py
        ```
     2. Open `notebooks/eda.ipynb` directly in your editor.
     3. Select the `.venv` directory created by `uv` as your Python kernel, and run the cells interactively.

---

## Part 5: Configuration (.env file)

The codebase requires connection settings for Elasticsearch and the path to the reference corpus text directory.

1. Inside the `pressmint` project folder, create a new file named `.env`.
2. Open it and specify the configurations:

```env
# Elasticsearch Connection Settings
ELASTICSEARCH_HOSTS=https://195.251.3.194:9200
ELASTICSEARCH_VERIFY_CERTS=false

# Authentication Settings
ELASTICSEARCH_USERNAME=your_username
ELASTICSEARCH_PASSWORD=your_password

# Reference Corpus Paths
KATHAREVOUSA_RAW_TEXTS=/absolute/path/to/katharevousa/sources/

```

