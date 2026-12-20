# Backend file guide

The FastAPI service is a modular monolith. It loads the router and four disease classifiers once per worker. A signed-in scan follows this path.

```text
REST request → session lookup → image validation and framing
             → normalized 224×224 RGB tensor
             → MobileNetV3 Small crop ranking
             → selected MobilePlantViT classifier
             → MySQL history insert → JSON response
```

The same tensor feeds both stages. A manual crop selection chooses the specialist. The router ranking still appears in signed-in results. MySQL contains users, session digests and scan results. The service does not persist images. See [README.md](README.md) for the API contract.

### FastAPI, accounts and predictions

| File | What it does |
| --- | --- |
| [app/main.py](app/main.py) | Builds FastAPI, loads the models, connects the configured database, installs request limits and registers routes and error handlers. |
| [app/api/routes.py](app/api/routes.py) | Health, crop catalog and prediction endpoints. Accepts image framing and saves signed-in results through the store. |
| [app/api/accounts.py](app/api/accounts.py) | Registration, login, logout, session authorization and the current user's history. |
| [app/api/limits.py](app/api/limits.py) | Limits POST bodies including chunked multipart uploads. |
| [app/accounts.py](app/accounts.py) | Pydantic account models and validation for names, usernames, Gmail, phone numbers and passwords. |
| [app/schemas.py](app/schemas.py) | Defines response structures for health, errors, scores, predictions and history. |
| [app/core/config.py](app/core/config.py) | Reads environment settings for the database, checkpoints, maximum dimensions, upload size and CPU concurrency. |
| [app/core/photo.py](app/core/photo.py) | Validates framing, checks image type and size, corrects EXIF orientation and extracts the requested area. |
| [app/core/errors.py](app/core/errors.py) | Defines a safe image error that the API and frontend can present to users. |
| [app/services/inference.py](app/services/inference.py) | Runs the router and specialist, computes softmax scores and builds the ranked response. |
| [app/services/store.py](app/services/store.py) | Handles MySQL connections, parameterized queries, Argon2id password hashing, session token digests, inserts and user-scoped history. |
| [app/ml/preprocessing.py](app/ml/preprocessing.py) | Resizes the selected RGB image with OpenCV, normalizes the color channels and creates a PyTorch batch. |
| [app/ml/mobileplant.py](app/ml/mobileplant.py) | Recreates the trained MobilePlantViT network, including convolution stages, attention, patch embedding, encoder and classifier. |
| [app/ml/registry.py](app/ml/registry.py) | Builds MobileNetV3 Small and the four MobilePlantViT heads, verifies hashes and loads the state dictionaries in evaluation mode. |

### Database and model assets

| File | What it does |
| --- | --- |
| [database/schema.sql](database/schema.sql) | Defines the MySQL tables, primary keys, unique identifiers, indexes and foreign keys. |
| [database/setup.py](database/setup.py) | One-time provisioning for a fresh MySQL installation. Creates the database, restricted service account and private credentials file. |
| [weights/manifest.json](weights/manifest.json) | Links each checkpoint to its checksum and training label order. |
| `weights/crop_router_model.pth` | MobileNetV3 Small weights for choosing among the four crops. |
| `weights/cashwe_model.pth` | Cashew specialist. The spelling matches the supplied checkpoint. |
| `weights/cassava_model.pth` | Cassava specialist. |
| `weights/maize_model.pth` | Maize specialist. |
| `weights/tomato_model.pth` | Tomato specialist. |

The schema has three tables. A user can own many sessions and many history rows.

| Table | Stored fields |
| --- | --- |
| `users` | Numeric ID, username, Gmail, name, phone, password hash and registration time. |
| `sessions` | Token digest, user ID and expiration time. |
| `history` | Scan ID, user ID, time, requested crop, top detected crop, specialist crop, top label, score and the full result JSON. |

### Startup, settings and tests

| File | Role |
| --- | --- |
| [start.command](start.command) | Starts only FastAPI with the private database configuration. |
| [requirements.txt](requirements.txt) | Runtime dependencies for the REST API, MySQL, hashing and model inference. |
| [requirements-dev.txt](requirements-dev.txt) | Backend test client, pytest and Ruff. |
| [pyproject.toml](pyproject.toml) | Test discovery, formatting and lint settings. |
| [.gitignore](.gitignore) | Excludes local configuration, weights, Python environments and caches from Git. |
| [tests/test_api.py](tests/test_api.py) | Real model predictions, multipart requests, image framing and invalid input. |
| [tests/test_accounts.py](tests/test_accounts.py) | Registration validation, token ownership, history and password redaction. |
| [tests/test_models.py](tests/test_models.py) | Notebook reference logits, normalization, file integrity and orientation. |
| [tests/test_framing.py](tests/test_framing.py) | Full images, manual crop positioning and older history compatibility. |
| [README.md](README.md) | Startup, database setup, API contract and test commands. |
| [ARCHITECTURE.md](ARCHITECTURE.md) | This file guide. |

Each __init__.py file marks its folder as a Python package.
