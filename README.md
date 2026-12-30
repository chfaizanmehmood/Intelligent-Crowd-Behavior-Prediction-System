# Intelligent Crowd Behavior Prediction System (ICBPS)

A React + Vite + TypeScript + Tailwind CSS frontend for crowd behavior prediction and monitoring.

## Tech Stack

- **React 18** + **TypeScript**
- **Vite 5** (build tool)
- **Tailwind CSS v3** (styling)
- **Lucide React** (icons)

## Setup & Run

```bash
# Install dependencies
npm install

# Start dev server
npm run dev

# Build for production
npm run build
```

## Login

The dashboard needs the backend (see the `main` branch) running on http://127.0.0.1:8000. Sign in with an account from
the database, or sign up and wait for an administrator to approve you.

## Screens

- **Dashboard**: overview of the analysed videos and latest alerts
- **Video upload**: upload a recorded crowd video
- **Analysis result**: people count, density and movement, step by step
- **Risk and alerts**: Safe / Warning / Dangerous levels and answering an alert
- **Reports**: patterns over several days
- **Activity log, Users, System settings**: for administrators
- **My profile**: name, picture and password

Recorded videos only: there is no live camera feed. The first prototype screens (mock data) are still in
`src/components` and are not used.

## Academic Project

Department of Computer Science — Final Year Project (FYP Phase 2)
Chaudhary Muhammad Irfan
