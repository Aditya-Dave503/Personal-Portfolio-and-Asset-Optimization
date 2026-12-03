# OptiWealth — ML-Driven Personal Portfolio & Asset Allocation Engine

![Build Passing](https://img.shields.io/badge/build-passing-brightgreen.svg)
![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)
[![License](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
![Course](https://img.shields.io/badge/Course-IT314_Software_Engineering-orange.svg)
[![Live Demo](https://img.shields.io/badge/Live_Website-Vercel-163A2F.svg)](https://personal-portfolio-and-asset-optimi.vercel.app/)

**Live Application:** [https://personal-portfolio-and-asset-optimi.vercel.app/](https://personal-portfolio-and-asset-optimi.vercel.app/)  
**Course:** IT314: Software Engineering (Autumn 2026–27) — **Group 29**  
**Institution:** Dhirubhai Ambani University | **Faculty Guide:** Dr. Saurabh Tiwari

OptiWealth is a full-stack personal portfolio management, goal simulation, and multi-asset optimization web application tailored for Indian retail investors. Using historical Indian market data, strictly causal machine learning return forecasts, and constrained quantitative optimization, the platform builds risk-calibrated portfolios across **four core Indian asset classes**: **Nifty 50 Equities (`NIFTY_EQUITIES`)**, **Mutual Funds (`MUTUAL_FUNDS`)**, **Gold (`MCX_GOLD`)**, and **10-Year Government Bonds (`GOVT_10Y_GSEC`)**.

---

## 📌 Table of Contents
- [Project Overview & Live Website Pages](#-project-overview--live-website-pages)
- [System Architecture](#-system-architecture)
- [Asset Universe & Domain Rules](#-asset-universe--domain-rules)
- [Machine Learning & Quantitative Pipeline](#-machine-learning--quantitative-pipeline)
- [Database Schema](#-database-schema)
- [Tech Stack](#-tech-stack)
- [Directory Structure](#-directory-structure)
- [Installation & Setup](#-installation--setup)
- [API Documentation](#-api-documentation)
- [Testing & Quality Assurance](#-testing--quality-assurance)
- [Future Scope & Roadmap](#-future-scope--roadmap)
- [Team Members (IT314 Software Engineering — Group 29)](#-team-members-it314-software-engineering--group-29)
- [License](#-license)

---

## 🌐 Project Overview & Live Website Pages

OptiWealth delivers an end-to-end guided financial planning workflow across the live web application:

1. **Landing & Authentication (`/`, `/register`, `/login`)**
   - Public overview explaining methodology and platform benefits, live backend health pill (`API Live` / `API Offline`), Argon2 password hashing (`pwdlib`), and 30-minute HS256 JWT bearer sessions (`localStorage` key `optiwealth_access_token`).
2. **Dashboard (`/dashboard`)**
   - Executive summary displaying **Recorded Holdings & Net Worth**, **Financial Goals**, **Latest Optimized Portfolio**, and **Risk Profile Score**.
   - Live **Market Outlook** card powered by a 2-state Gaussian Hidden Markov Model (`Low-Vol Bull` / `High-Vol Bear`) and ML asset return forecasts.
   - Read-only **Auto-Update Pipeline** status card (kept `OFF` / admin-restricted by default).
3. **Risk Profiling (`/risk-profile`)**
   - Bi-directional, fixed-point INR and `%` loss tolerance synchronization (`core/risk_math.py` and `riskLossMath.js`) with preset chips and profile creation/updates (`POST /api/v1/risk-profiles/`, `PATCH /api/v1/risk-profiles/me`).
   - ML risk scoring (`1`–`10` integer scale mapping to *Conservative*, *Moderate*, and *Aggressive* tiers) plus an interactive **Investor Style Explorer** preview.
4. **Financial Goals & Monte Carlo Simulator (`/goals`)**
   - Full CRUD management for dated milestones (`retirement`, `house_down_payment`, `higher_education`, `other`) with category filters, search, multi-criteria sorting, runway countdowns, and a one-click **Optimize for Goal** shortcut.
   - Built-in **1,000-path GBM Monte Carlo Simulator** (`POST /api/v1/analytics/goals/simulate`) calculating attainment probability, P10/P50/P90 terminal wealth, Fisher inflation-adjusted purchasing power, and visual trajectory curves.
5. **Holdings & Net Worth Tracking (`/holdings`)**
   - Record, update, filter, search, and delete current holdings with quick asset presets, total invested vs. current net worth aggregation, and unrealized Profit/Loss tracking.
6. **Portfolio Optimization & Quantitative Insights (`/portfolio`)**
   - Generates optimal 4-asset weights using **Black-Litterman**, **Maximum Sharpe Ratio**, or **Minimum Variance** (`POST /api/v1/portfolios/optimize`), enforcing risk-tier bounds and 1-month `99%` Value-at-Risk (`VaR`) loss caps.
   - Compares recommended weights against recorded holdings and exposes deep analytics tabs (`GET /api/v1/analytics/portfolios/{id}/insights` and `/rebalance`):
     - **Downside Tail Risk & Inflation:** Cornish-Fisher modified VaR / CVaR and interactive CPI inflation-adjusted wealth projection.
     - **Stress Testing & Benchmark:** `2020_COVID` historical crisis drawdown comparison and Hierarchical Risk Parity (HRP) benchmark.
     - **Explainability (XAI):** Top-3 causal feature drivers behind asset return predictions.
     - **Drift Rebalancing:** Self-financing `BUY` / `SELL` / `HOLD` INR trade instructions when drift exceeds threshold (default `5%`).

---

## 🏗 System Architecture

OptiWealth uses a decoupled, layered web and ML architecture:

```
+-------------------------------------------------------------------+
|                     Frontend SPA (Vercel)                         |
|   React + Vite + React Router (Landing, Auth, Dashboard,          |
|   RiskProfile, Goals, Holdings, Portfolio, Insights, Rebalance)   |
+---------------------------------+---------------------------------+
                                  | HTTPS REST + Bearer JWT
                                  v
+-------------------------------------------------------------------+
|                   FastAPI Backend (Render)                        |
|  - CORS & Auth Middleware (Argon2 + HS256 JWT + Tenant Isolation) |
|  - REST Routers (/auth, /users, /risk-profiles, /goals,           |
|                  /holdings, /portfolios, /analytics, /mlops)      |
|  - Service Layer & Fixed-Point Validation (_validate_ml_result)   |
+----------------+--------------------------------+-----------------+
                 |                                |
                 v                                v
+----------------------------------+   +----------------------------+
|   PostgreSQL (Neon + Alembic)    |   |  Quantitative & ML Engine  |
|  - users, risk_profiles, goals   |   |  - indian_market_data.py   |
|  - holdings, portfolios          |   |  - ml_engine / predict     |
|  - portfolio_allocations         |   |  - portfolio_optimizer     |
|  - daily_asset_prices, mlops_*   |   |  - risk_profiler, hmm      |
+----------------------------------+   |  - tail_risk, xai, hrp     |
                                       |  - goal_simulator, etc.    |
                                       +----------------------------+
```

---

## 📊 Asset Universe & Domain Rules

All active portfolio optimizations allocate strictly across four verified Indian asset classes (**Silver / `SLV` is intentionally excluded** across data loaders, holdings presets, and optimizers):

| Asset Code | Asset Class | Risk Tier | Role in Portfolio |
| :--- | :--- | :--- | :--- |
| `NIFTY_EQUITIES` | Nifty 50 Equities / Index ETFs | High Risk / Growth | Long-term capital appreciation |
| `MUTUAL_FUNDS` | Diversified Indian Mutual Funds | Moderate to High Risk | Active diversification & SIP compounding |
| `MCX_GOLD` | Gold (MCX / Sovereign Gold) | Moderate Risk | Inflation hedge & equity-downturn buffer |
| `GOVT_10Y_GSEC` | Indian 10-Year Government Bonds (G-Sec) | Low Risk | Capital preservation & fixed-income stability |

**Core Financial & Mathematical Invariants:**
- **Simplex & Long-Only Constraint:** $\sum_{i=1}^{4} w_i = 1.0$, with $w_i \ge 0$ (no short-selling or leverage).
- **Risk-Tier Classification:** Integer risk scores `1–3` (*Conservative*), `4–7` (*Moderate*), and `8–10` (*Aggressive*).
- **99% Monthly VaR Safety Gate:** Parametric 1-month `99%` VaR is verified against the investor's effective INR loss cap before saving any recommendation; unfeasible allocations return `HTTP 422`.
- **Indian Benchmark Standards:** Currency formatted in INR (`en-IN`), `6.5%` annual risk-free rate for Sharpe ratio calculations, and bond yield changes converted via Modified Duration ($6.8\text{y}$) and Convexity ($55.0$).

---

## 🧠 Machine Learning & Quantitative Pipeline

- **Causal Return Forecasting (`backend/ml/ml_engine.py`, `predict.py`):** Uses 14 strictly zero-lookahead technical/macro features with `HistGradientBoostingRegressor` models trained via walk-forward `TimeSeriesSplit` with a **21-day purged embargo gap** and Rank Information Coefficient (IC) evaluation.
- **Psychometric Risk Profiler (`backend/ml/risk_profiler.py`):** Calibrates investment horizon and drawdown tolerance into an objective `1–10` risk budget score.
- **Portfolio Optimization (`backend/ml/portfolio_optimizer.py`, `pipeline.py`):** Applies Ledoit-Wolf shrinkage covariance estimation and SLSQP constrained optimization across `black_litterman`, `max_sharpe`, and `min_variance` modes.
- **Quantitative Analytics Suite:** 2-state Gaussian HMM regime model (`regime_model.py`), Cornish-Fisher modified VaR/CVaR (`tail_risk.py`), Fisher-equation inflation discounting (`inflation_calculator.py`), 2020 COVID crisis stress backtester (`crisis_simulator.py`), Hierarchical Risk Parity (`hrp_optimizer.py`), vectorized 1,000-path GBM goal simulator (`goal_simulator.py`), self-financing drift rebalancer (`rebalancer.py`), and top-3 feature XAI (`xai_explainer.py`).

---

## 🗄 Database Schema

Managed via SQLAlchemy 2.0 ORM and Alembic migrations (`7e5fd4be7be4` → `39b1c6c6896c` → `c6a2e8b4731f` → `a68422948337` → `d4b7c9e21f0a` → `e8f1a3b92c4d`):

- `users`: Authenticated user accounts (`id`, unique `email`, Argon2 `password_hash`, `created_at`).
- `risk_profiles`: `1:1` per user (`calculated_risk_score`, `max_loss_amount`, `max_loss_percentage`, `investment_horizon_years`).
- `goals`: `1:N` user milestones (`name`, `category`, `target_amount`, `target_date`).
- `holdings`: `1:N` recorded positions (`asset_code`, `asset_class`, `instrument_name`, `quantity`, `purchase_value`, `current_value`).
- `portfolios` & `portfolio_allocations`: Saved optimization snapshots and per-asset weight/rupee breakdowns.
- `daily_asset_prices`, `model_training_runs`, `mlops_automation_settings`, `mlops_model_artifacts`: Market history, training audit logs, and DB-backed model artifact persistence (`OFF` by default).

---

## 🛠 Tech Stack

| Layer | Technology |
| :--- | :--- |
| **Frontend SPA** | React, Vite, React Router DOM, Vanilla CSS3 (Vercel + SPA routing) |
| **Backend API** | Python 3.10+, FastAPI (`0.141.1`), Uvicorn, Pydantic Settings (`2.15.0`) |
| **Authentication** | Argon2 (`pwdlib`, `argon2-cffi`) + HS256 JWT (`PyJWT`) |
| **Database & Migrations** | PostgreSQL (Neon in production, SQLite isolated in tests), SQLAlchemy (`2.0.54`), Alembic (`1.20.0`) |
| **Machine Learning & Quant** | Scikit-learn (`1.9.1`), NumPy, Pandas, SciPy, Joblib, MLflow, `yfinance` |
| **Testing** | PyTest (`pytest 9.1.1`, `pytest-cov`) + Node.js Built-in Test Runner (`node --test`) |

---

## 📂 Directory Structure

```text
Personal-Portfolio-and-Asset-Optimization/
├── backend/
│   ├── alembic/                  # Alembic env & versioned migrations
│   ├── api/v1/
│   │   ├── router.py             # API v1 router registration
│   │   └── endpoints/            # auth, users, risk_profiles, goals, holdings, portfolios, analytics, mlops
│   ├── core/                     # config.py, database.py, security.py, risk_math.py
│   ├── data/                     # Raw & processed 10-year Indian market datasets
│   ├── ml/                       # ML forecasting, optimizers, risk profiler, analytics, saved_models & ml/tests/
│   ├── models/                   # SQLAlchemy ORM models
│   ├── questionnaire/            # Risk questionnaire definitions
│   ├── schemas/                  # Pydantic v2 request/response schemas
│   ├── scripts/                  # Isolated mutation audit script
│   ├── services/                 # Business logic, validation gates & MLOps automation
│   ├── tests/                    # Backend unit, integration, NFR & black-box acceptance suites
│   ├── main.py                   # FastAPI entrypoint, lifespan & CORS configuration
│   └── requirements.txt
├── frontend/
│   ├── api/                      # Vercel serverless cron relay (cron-mlops.js)
│   ├── src/
│   │   ├── components/           # Layout, Notice, ProtectedRoute
│   │   ├── context/              # AuthContext.jsx
│   │   ├── pages/                # Landing, Login, Register, Dashboard, RiskProfile, Goals, Holdings, Portfolio
│   │   ├── services/             # api.js (centralized HTTP + AbortController timeouts)
│   │   ├── utils/                # riskLossMath.js (fixed-point INR / % sync)
│   │   ├── App.jsx
│   │   └── styles.css
│   ├── tests/                    # Node GUI & client utility tests
│   ├── package.json
│   └── vercel.json
├── docs/                         # IT314 SRS, Sprint Details, Design Docs & Testing Reports
├── README.md
└── LICENSE
```

---

## 🚀 Installation & Setup

### Prerequisites
- Python `3.10+`
- PostgreSQL (or Neon DB URL)
- Node.js `18+` and `npm`

### 1. Backend Setup
```bash
git clone https://github.com/Aditya-Dave503/Personal-Portfolio-and-Asset-Optimization.git
cd Personal-Portfolio-and-Asset-Optimization/backend

python -m venv .venv
# Windows: .venv\Scripts\activate
source .venv/bin/activate

pip install -r requirements.txt
```

Create `backend/.env` (see `backend/.env.example`):
```env
DATABASE_URL=postgresql://username:password@localhost:5432/optiwealth
JWT_SECRET_KEY=replace_with_a_secure_secret_key_at_least_32_bytes
JWT_ALGORITHM=HS256
JWT_ACCESS_TOKEN_EXPIRE_MINUTES=30
CRON_SECRET=replace_with_a_random_cron_secret
```

Apply migrations and start FastAPI:
```bash
python -m alembic upgrade head
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```
Interactive Swagger API docs are served at `http://localhost:8000/docs`.

### 2. Frontend Setup
```bash
cd ../frontend
npm install
```

Create `frontend/.env`:
```env
VITE_API_URL=http://localhost:8000
```

Run the Vite development server (`http://localhost:5173`) or build for production:
```bash
npm run dev
npm run build
```

---

## 🔌 API Documentation

All application routes are mounted under `/api/v1` (except root/health checks):

| Group | Method | Endpoint | Description | Auth |
| :--- | :--- | :--- | :--- | :--- |
| **System** | `GET` | `/` & `/health` | Service banner & health status check | Public |
| **Auth** | `POST` | `/api/v1/auth/register` | Register a new investor account | Public |
| **Auth** | `POST` | `/api/v1/auth/login` | Authenticate and issue Bearer JWT | Public |
| **Auth** | `GET` | `/api/v1/auth/me` | Retrieve active authenticated user | JWT |
| **Users** | `GET` | `/api/v1/users/` & `/{user_id}` | Retrieve own authenticated user profile | JWT |
| **Risk Profile** | `POST` | `/api/v1/risk-profiles/` | Create risk profile & compute ML score (`1–10`) | JWT |
| **Risk Profile** | `GET` | `/api/v1/risk-profiles/me` | Get saved risk profile | JWT |
| **Risk Profile** | `PATCH` | `/api/v1/risk-profiles/me` | Update risk profile & recalculate score | JWT |
| **Goals** | `POST`, `GET` | `/api/v1/goals/` | Create or list user financial goals | JWT |
| **Goals** | `GET`, `PATCH`, `DELETE` | `/api/v1/goals/{goal_id}` | Read, update, or delete a specific goal | JWT |
| **Holdings** | `POST`, `GET` | `/api/v1/holdings/` | Record or list current asset holdings | JWT |
| **Holdings** | `GET`, `PUT`, `DELETE` | `/api/v1/holdings/{holding_id}` | Read, update, or delete a specific holding | JWT |
| **Portfolios** | `POST` | `/api/v1/portfolios/optimize` | Run 4-asset ML optimizer & enforce 99% VaR cap | JWT |
| **Portfolios** | `GET` | `/api/v1/portfolios/` & `/{id}` | List or inspect saved portfolio snapshots | JWT |
| **Portfolios** | `GET` | `/api/v1/portfolios/{id}/allocations` | Get asset weights & rupee breakdown | JWT |
| **Portfolios** | `GET` | `/api/v1/portfolios/{id}/comparison` | Compare target allocation against current holdings | JWT |
| **Analytics** | `GET` | `/api/v1/analytics/market-outlook` | HMM market regime & asset return forecasts | JWT |
| **Analytics** | `POST` | `/api/v1/analytics/goals/simulate` | 1,000-path Monte Carlo & Fisher inflation sim | JWT |
| **Analytics** | `GET` | `/api/v1/analytics/portfolios/{id}/insights` | Tail risk, real wealth, 2020 COVID test, XAI & HRP | JWT |
| **Analytics** | `GET` | `/api/v1/analytics/portfolios/{id}/rebalance` | Drift check & self-financing BUY/SELL/HOLD plan | JWT |
| **MLOps** | `GET`, `PATCH` | `/api/v1/mlops/settings` | View or admin-toggle auto-update settings (`OFF` default) | JWT / Admin |
| **MLOps** | `GET` | `/api/v1/mlops/runs` | List recent model training audit records | JWT |
| **MLOps** | `POST` | `/api/v1/mlops/sync-and-train` | Admin/cron-triggered ingestion & model retraining | Admin / Cron Secret |

---

## 🧪 Testing & Quality Assurance

The codebase includes automated unit, white-box, black-box/acceptance, GUI, mutation, and non-functional test suites, along with full project documentation in [`docs/`](docs/):

### Documentation, Presentation & Contribution Deliverables
- [`docs/OptiWealth_Requirements_Specification.docx`](docs/OptiWealth_Requirements_Specification.docx)
- [`docs/OptiWealth_Incomplete_and_Future_Requirements.docx`](docs/OptiWealth_Incomplete_and_Future_Requirements.docx)
- [`docs/OptiWealth_Sprint_Details.docx`](docs/OptiWealth_Sprint_Details.docx)
- [`docs/OptiWealth_System_and_Object_Design.docx`](docs/OptiWealth_System_and_Object_Design.docx)
- [`docs/OptiWealth_Unit_Testing_and_Coverage(White Box).docx`](docs/OptiWealth_Unit_Testing_and_Coverage%28White%20Box%29.docx)
- [`docs/OptiWealth_System_Testing(Black Box).docx`](docs/OptiWealth_System_Testing%28Black%20Box%29.docx)
- [`docs/OptiWealth_GUI_Testing.docx`](docs/OptiWealth_GUI_Testing.docx)
- [`docs/OptiWealth_Mutation_Testing.docx`](docs/OptiWealth_Mutation_Testing.docx)
- [`docs/OptiWealth_Non_Functional_Testing.docx`](docs/OptiWealth_Non_Functional_Testing.docx)
- [`presentation/OptiWealth_Final_Project_Presentation.pptx`](presentation/OptiWealth_Final_Project_Presentation.pptx) ([PDF](presentation/OptiWealth_Final_Project_Presentation.pdf))
- [`contribution/Group_29_Contribution_Report.pdf`](contribution/Group_29_Contribution_Report.pdf) ([DOCX](contribution/Group_29_Contribution_Report.docx))
- [`other_artifacts/slack/`](other_artifacts/slack/) — Team Slack collaboration screenshots (`21` screenshots)

### Running the Verification Suites
```bash
# 1. Backend Unit, Black-Box/Acceptance & Non-Functional Suite + 100% Core/Services Coverage (from backend/)
DATABASE_URL="sqlite:///:memory:" JWT_SECRET_KEY="test-secret-key-at-least-32-bytes-long!" \
python -m pytest tests/test_unit_100pct_coverage.py tests/test_risk_math.py tests/test_holding_service.py \
  tests/test_portfolio_service.py tests/test_portfolio_comparison_service.py tests/test_risk_profile_service.py \
  tests/test_non_functional.py tests/test_system_blackbox_acceptance.py ml/tests/test_full_coverage_and_mutations.py \
  --cov=core.risk_math --cov=core.security --cov=questionnaire.risk_questionnaire \
  --cov=services.goal_service --cov=services.holding_service --cov=services.portfolio_comparison_service \
  --cov=services.portfolio_service --cov=services.risk_profile_service --cov=services.user_service \
  --cov-report=term-missing -q

# 2. Full Machine Learning & Analytics Suite (from backend/ml/)
python -m pytest tests --cov=. --cov-report=term-missing -q

# 3. Isolated 16-Mutant Source-Mutation Audit (from backend/)
python scripts/run_mutation_audit.py

# 4. Frontend GUI & Utility Tests (from repo root)
node --test frontend/tests/guiPagesAndRoutes.test.mjs frontend/tests/guiFlowsAndInteractions.test.mjs frontend/tests/apiAndRiskMath.test.mjs
```

- **Optimizer Invariance Tests:** Verifies all resulting asset weights $\sum w_i = 1.0$ and no allocation is negative.
- **Drawdown Cap Verification:** Asserts simulated worst-case VaR does not violate the maximum user-defined capital loss.
- **Security & Isolation Checks:** Verifies Argon2 password hashing, JWT tamper/expiry rejection, and strict cross-tenant `404` isolation.

---

## 🗺 Future Scope & Roadmap

Aligned with Section 7 (*Requirements Not Completed / Partially Built / Future Scope*) of our Requirements Specification:

### Partially Built / Guarded MLOps Enhancements (Kept Disabled in Production Pending Hardening)
- [ ] **Genuine Multi-Asset Live Data Feeds (`FR-FUT-01`):** Replace incremental `MUTUAL_FUNDS` (`0.85x` Nifty benchmark proxy) and `GOVT_10Y_GSEC` (`0.068/252` carry proxy) approximations with real AMFI NAV and RBI sovereign yield feeds.
- [ ] **Macro-Aware Retraining & Model Validation Gating (`FR-FUT-02`):** Pass macroeconomic yield features (`macro_df`) into `mlops_automation.py` retraining and compare validation accuracy against active models before promoting `.joblib` artifacts.
- [ ] **Crash-Safe Out-of-Process Workers (`FR-FUT-03`, `NFR-FUT-01`):** Move model retraining off the live web server into an isolated background worker with timeout/stuck-lock recovery (`is_running`).

### Planned Product & Engineering Roadmap
- [ ] **Subscription Tiers & Payment Integration (`FR-FUT-04`):** Add Free, Monthly, Annual, and Institutional plans with Razorpay/Stripe webhook entitlement enforcement.
- [ ] **5-Question Behavioral Risk Questionnaire UI/API Integration (`FR-FUT-05`):** Wire `backend/questionnaire/risk_questionnaire.py` directly into the live `/risk-profile` workflow.
- [ ] **Multi-Stock & Fund Goal Optimizer Web UI (`FR-FUT-06`, `FR-FUT-09`):** Expose `backend/ml/goal_optimizer.py` (currently CLI) via web UI with accept/reject stock suggestion tracking.
- [ ] **Mandatory Investment Disclaimers & Downloadable PDF Advisory Reports (`FR-FUT-07`, `FR-FUT-08`):** Add compliance banners across recommendation views and formatted PDF allocation/analytics export.
- [ ] **Expanded Asset Universe, Broker Sync & Drift Alerts (`FR-FUT-10`, `FR-FUT-11`):** Direct broker integration (Zerodha Kite / Groww API), AAA/AA+ corporate bonds, multi-crisis scenario library, and email drift alerts.
- [ ] **Deep Reinforcement Learning & Multi-Lingual Accessibility (`FR-FUT-12`, `NFR-FUT-02`..`05`):** DRL-based continuous tactical reallocation, Redis caching/rate limiting, enhanced field encryption, and automated accessibility/browser regression gates.

---

## 👥 Team Members (IT314 Software Engineering — Group 29)

| Sr. | Student Name | Student ID | Primary Role & Focus Area |
| :-: | :--- | :--- | :--- |
| 1 | **Aditya Dave** *(Team Lead)* | `202401413` | Team Lead, ML Architecture, Optimizers, PR Integration & Deployment |
| 2 | **Tirth Ditani** | `202401417` | Backend Architecture, Database Models, Security & ML Service Wiring |
| 3 | **Tirth Gajera** | `202401420` | User Management API, Routing, Integration Tests & Production CORS |
| 4 | **Vanshi Parikh** | `202401443` | ML Data Engineering, Market Dataset Curation & Dataset Audit |
| 5 | **Marm Bhatt** | `202401408` | Frontend UI/UX (React + Vite) & Analytics API Integration |
| 6 | **Khush Vaghela** | `202401496` | ML Testing Suite, MLOps Automation & Project Documentation |
| 7 | **Kush Gandhi** | `202401421` | Feature Engineering Support & ML Test Synchronization |
| 8 | **Harshil Shah** | `202401468` | Holdings & Portfolio Backend API Development |
| 9 | **Rushabh Shah** | `202401463` | Risk Profile Model, CRUD API & Reassessment Prototyping |
| 10 | **Jayraj Baria** | `202401406` | Manual Testing & Functional QA Support |
| 11 | **Utpal Mangroliya** | `202401462` | Manual Testing & Functional QA Support |

---

## 📄 License
Distributed under the Apache 2.0 License. See `LICENSE` for more information.
