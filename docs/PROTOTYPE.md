# Research prototype

The Streamlit interface and FastAPI service support individual and batch advertisement screening (up to 100 inputs), a model registry, health checks, analysis statistics and feature-level explanations. The request schema supports 13 advertisement fields and requires a description.

Existing unit and integration tests address input validation, threshold consistency, score/contribution reconstruction, repeatability and exclusion of raw advertisement text from the analysis-log schema. These are software-functionality checks, not evidence of prospective screening effectiveness. The prototype uses the original grouped-model registry; it is distinct from the five-repetition research evaluation. No new service tests were conducted during manuscript revision.
