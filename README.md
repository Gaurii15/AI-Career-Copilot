# 🚀 AI Career Copilot

### Your AI-Powered Career Preparation Assistant

AI Career Copilot is a full-stack web application designed to help job seekers improve their resumes and prepare for interviews using Artificial Intelligence.

The platform provides AI-powered resume analysis, personalized improvement suggestions, mock interview practice, answer evaluation, and performance feedback — all in one place.

<p align="center">
  <a href="https://ai-career-copilot-oglh.onrender.com">
    <strong>🌐 Live Application</strong>
  </a>
  &nbsp; | &nbsp;
  <a href="https://github.com/Gaurii15/AI-Career-Copilot">
    <strong>💻 GitHub Repository</strong>
  </a>
</p>

---

## 📸 Application Preview

### 1. Home Page

The landing page introduces the platform and its career preparation capabilities.

![Home Page](screenshots/HomePage.png)

### 2. User Dashboard

A centralized dashboard for accessing resume analysis, mock interviews, and previous activities.

![Dashboard](screenshots/Dashboard.png)

### 3. Resume Analysis

Upload a resume and select a target job role to receive AI-powered insights, skill identification, and recommendations for improvement.

![Resume Analysis](screenshots/ResumeAnalysis.png)

### 4. Resume Analysis History

Access previously generated resume analysis reports and review saved results.

![History](screenshots/History.png)

### 5. Mock Interview

Practice interview questions across different categories and submit answers for evaluation.

![Mock Interview](screenshots/MockAnalysis1.png)

### 6. Mock Interview Evaluation

Review interview performance through structured scores, feedback, strengths, and suggestions for improvement.

![Mock Interview Evaluation](screenshots/MockAnalysis2.png)

---

## ✨ Key Features

### 🔐 User Authentication
- User registration and login.
- Secure password hashing.
- Session-based authentication.
- User-specific reports and interview history.

### 📄 AI Resume Analyzer
- Upload resumes for analysis.
- Analyze resumes against a selected job role.
- Identify relevant skills and qualifications.
- Generate personalized improvement recommendations.
- Generate interview preparation questions.
- Save and revisit previous analysis reports.

### 🎯 AI Mock Interview
- Practice technical, project-based, behavioral, and HR interview questions.
- Submit answers for AI-powered evaluation.
- Receive structured feedback and improvement suggestions.
- Get category-specific evaluation scores.
- Review previous interview sessions.

### 📊 Interview Evaluation System
- Category-specific evaluation rubrics.
- Weighted scoring calculated by application logic.
- Evaluate answer relevance, completeness, clarity, and other applicable criteria.
- Identify strengths and areas requiring improvement.
- Provide suggested answer guidance.

### 🖥️ User Interface
- Modern and responsive interface.
- Light and dark mode toggle.
- Organized dashboard and result pages.
- Easy navigation and user-friendly experience.

---

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend Framework | Flask |
| Frontend | HTML, CSS, JavaScript |
| Template Engine | Jinja2 |
| Database | TiDB Cloud |
| ORM | SQLAlchemy |
| AI Integration | Groq API |
| AI Model | OpenAI GPT-OSS 20B (via Groq) |
| Authentication | Flask Sessions, Werkzeug |
| Deployment | Render |
| Version Control | Git and GitHub |

---

## 🏗️ Project Architecture

The application follows a modular structure that separates routes, AI integration, business logic, database operations, templates, and static assets.

```text
AI-Career-Copilot/
│
├── app.py
├── ai.py
├── analysis_service.py
├── mock_interview_service.py
├── db.py
├── models.py
├── create_tables.py
│
├── templates/
│   ├── base.html
│   ├── home.html
│   ├── dashboard.html
│   ├── login.html
│   ├── signup.html
│   ├── history.html
│   ├── mock_interview.html
│   └── mock_interview_history.html
│
├── static/
│   └── style.css
│
├── screenshots/
│   ├── Dashboard.png
│   ├── History.png
│   ├── HomePage.png
│   ├── MockAnalysis1.png
│   ├── MockAnalysis2.png
│   └── ResumeAnalysis.png
│
├── tests/
│
├── certs/
│   └── ca.pem.pem
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## ⚙️ Installation and Setup

Follow these instructions to run AI Career Copilot locally.

### Prerequisites

- Python 3.10 or above.
- Git.
- Groq API key.
- TiDB Cloud database credentials.

### 1. Clone the Repository

```bash
git clone https://github.com/Gaurii15/AI-Career-Copilot.git
cd AI-Career-Copilot
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.venv\Scripts\Activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables

Create a `.env` file in the project root directory.

Add the following configuration:

```env
SECRET_KEY=your_secure_secret_key
APP_ENV=development

AI_PROVIDER=groq
GROQ_API_KEY=your_groq_api_key

DATABASE_URL=your_tidb_database_url
TIDB_CA_PATH=certs/ca.pem.pem
```

**Important:** Replace the placeholder values with your own credentials. Never upload your `.env` file, API keys, database credentials, or secret keys to GitHub.

### 5. Run the Application

```bash
python app.py
```

Open your browser and visit:

```text
http://127.0.0.1:5000
```

---

## ☁️ Deployment

AI Career Copilot is deployed on **Render** and connected to a TiDB Cloud database.

Deployment configuration:

| Setting | Value |
|---|---|
| Hosting Platform | Render |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app` |
| Database | TiDB Cloud |
| AI Provider | Groq API |

Sensitive environment variables are configured through the Render dashboard rather than stored in the source code.

---

## 🔒 Security Practices

- Passwords are stored using Werkzeug password hashing.
- Sensitive configuration is managed through environment variables.
- `.env` and private configuration files are excluded using `.gitignore`.
- User-specific application data is associated with authenticated sessions.
- Database connections use the configured secure connection settings.

---

## 🎯 Project Objectives

- Build a practical AI-powered career preparation platform.
- Simplify resume evaluation and identify skill gaps.
- Help users prepare for different types of interviews.
- Provide structured feedback to improve interview answers.
- Develop a full-stack application integrating Python, databases, and AI APIs.

---

## 🚀 Future Enhancements

- Improve reliability of AI-generated interview evaluations.
- Add more personalized interview preparation workflows.
- Introduce advanced performance analytics.
- Enhance resume scoring and job-description matching.
- Add more interview categories and question difficulty levels.

---

## 👩‍💻 Developer

**Gauri Borse**

AI Career Copilot — Developed as a full-stack AI-powered career preparation project.

---

⭐ If you find this project interesting, consider starring the repository!

