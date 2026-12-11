# Alex Morgan
Software Engineer · Austin, TX · alex.morgan@example.com · (555) 010-2233 · github.com/alexmorgan-dev

## Summary
Backend-leaning software engineer with 6 years of experience building data-heavy web products in Python and TypeScript. Enjoys turning messy business processes into reliable APIs, and has recently been shipping LLM features into production. Comfortable owning a service end to end, from schema design to on-call.

## Experience

### Senior Software Engineer, Fieldnote Analytics (2022 - Present)
- Lead engineer on the ingestion platform that processes 40M events/day using Python, FastAPI and Kafka; cut p95 ingestion latency from 2.1s to 450ms.
- Designed a PostgreSQL partitioning strategy that reduced storage costs by 35% and made 90-day reports 6x faster.
- Built the company's first LLM feature: a support-ticket summarizer using a retrieval step over help-center articles (RAG) with pgvector. Shipped evaluation harness with 200 labelled tickets.
- Moved services from EC2 to Docker containers on AWS ECS; wrote the GitHub Actions CI/CD pipelines used by 4 teams.
- Mentored 3 junior engineers; ran the weekly architecture review.

### Software Engineer, Brightpath Logistics (2019 - 2022)
- Built REST APIs in Django for route planning used by 1,200 drivers daily.
- Created a React and TypeScript dispatcher dashboard; introduced Jest and React Testing Library, raising frontend coverage from 10% to 70%.
- Integrated with third-party carrier APIs; added Redis caching that cut external API spend by 25%.
- Participated in on-call rotation; wrote runbooks and Grafana dashboards for the routing service.

### Junior Developer, Kettle & Co. Digital Agency (2018 - 2019)
- Delivered 10+ client websites with JavaScript, HTML/CSS and Node.js.
- Automated deployment of client sites, saving roughly 5 hours per week.

## Skills
Languages: Python, TypeScript, JavaScript, SQL
Frameworks: FastAPI, Django, React, Node.js
Data: PostgreSQL, Redis, Kafka, pgvector
Cloud & DevOps: AWS (ECS, S3, Lambda), Docker, GitHub Actions, Grafana
Practices: Unit testing with pytest and Jest, Agile/Scrum, code review, mentoring

## Education
B.S. Computer Science, University of Texas at Dallas (2014 - 2018)

## Projects
- **ResumeRadar** (side project): a small Python CLI that scores resumes against job ads with spaCy keyword matching.
- Open-source contributor to a FastAPI pagination library (3 merged PRs).
