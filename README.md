# MobilePlant · FastAPI backend

FastAPI serves the [Leaflens Streamlit frontend](https://github.com/Varun-tej-reddy/MobileViT_Plant_Desease_Detection) on port 8010. The repository includes the MobileNetV3 Small crop router, four MobilePlantViT condition classifiers and the MySQL schema for accounts and scan history.

## Fresh installation

Use Python 3.12 and a local MySQL 8 or newer installation. Run the commands below from the backend directory. For an existing setup, set `PLANT_DB_CONFIG` to your private configuration path and skip `database.setup`.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m database.setup
./start.command
```

The one-time setup prompts for an administrator password, creates the schema and a restricted service account, and saves that account's credentials privately. To reuse an existing configuration elsewhere, skip setup and set `PLANT_DB_CONFIG` to its absolute path. Never commit the credentials file.

To run inference only without accounts or history on a separate port, run `env -u PLANT_DB_CONFIG .venv/bin/python -m uvicorn app.main:app --host 127.0.0.1 --port 8000`. Use the database-enabled launcher on 8010 for Leaflens.

Open [API docs](http://127.0.0.1:8010/docs) or check [model readiness](http://127.0.0.1:8010/health) after startup.

## Privacy and authentication

- The local database is `leaflens`. Table definitions are in `database/schema.sql`. The local service account can select and insert users and history, and manage sessions. The app does not store the MySQL administrator password.
- User passwords are salted and hashed with Argon2id. SQL queries bind values as parameters. Gmail and phone entries are format-checked only. There is no email or SMS ownership verification.
- Authentication returns an opaque bearer token. MySQL stores its digest with a 12-hour expiry. Signing out revokes the session. Reloading a Streamlit browser session may require signing in again.
- Each successful signed-in scan writes its user ID, time, optional requested crop, router winner, classified crop, condition, score and full response to `history`. The API derives ownership from the session. Uploaded photos and filenames are excluded from the database. The preview is held temporarily in the session and uploads may be spooled to disk during processing.
- Both servers bind to loopback. This is a local app. Add TLS, request throttling and deployment access controls before public use.

## API and Flutter

The launcher starts [FastAPI documentation](http://127.0.0.1:8010/docs) on port 8010. Streamlit makes HTTP requests to the same REST endpoints available to a Flutter client. A physical phone cannot reach a loopback-only service without a separate network configuration.

| Method | Route | Payload or response |
| --- | --- | --- |
| POST | `/api/v1/auth/register` | JSON with `full_name`, `username`, `gmail`, `phone`, `password`. Returns an access token, expiry and user. |
| POST | `/api/v1/auth/login` | JSON with `identifier` and `password`. Returns a new session. |
| POST | `/api/v1/auth/logout` | Revokes the bearer token. |
| POST | `/api/v1/predict?top_k=7` | Multipart binary `file` with optional `crop`, `zoom`, `pan_x` and `pan_y` fields. Returns the prediction and saves history. |
| GET | `/api/v1/history` | Private results. Optional `limit` from 1 to 50 and `before` for pagination using a previous result ID. |
| GET | `/api/v1/crops` | Original labels in training order. |
| GET | `/health` | Model readiness and loaded count. |

Send `Authorization: Bearer <access_token>` for predictions, history and logout. Send the original photo. Omit the framing fields for a full photo, or send `zoom` from 1 to 4 with `pan_x` and `pan_y` from 0 to 1. The position defaults to 0.5 on each axis. For example, `zoom=2`, `pan_x=1`, `pan_y=0` selects the top-right quarter. The backend applies the selection once to the original image before resizing. The same three fields are returned and stored in the result JSON. The `crop_scores` array is sorted from highest to lowest. The `crop` field identifies the condition model used. When manually selected, `crop_source` is `user` and `crop_confidence` is null. The router ranking remains available. The `prediction` field contains the top condition. The `alternatives` array holds the remaining results. The `top_k` parameter defaults to 3 and includes the winner. Leaflens requests 7 to cover every condition.

## Training notebooks

Open a notebook to review the training code and saved results. To rerun training in Google Colab, update the dataset and checkpoint paths for your Google Drive. The API loads the saved weights directly.

| Model | Notebook | Trained weights |
| --- | --- | --- |
| Crop router | [CCMT_Parent_Crop_Classifier_MobileNetV3_Colab.ipynb](notebooks/CCMT_Parent_Crop_Classifier_MobileNetV3_Colab.ipynb) | [crop_router_model.pth](weights/crop_router_model.pth) |
| Cashew | [ViT_Cashew.ipynb](notebooks/ViT_Cashew.ipynb) | [cashwe_model.pth](weights/cashwe_model.pth) |
| Cassava | [ViT_Cassava.ipynb](notebooks/ViT_Cassava.ipynb) | [cassava_model.pth](weights/cassava_model.pth) |
| Maize | [ViT_Maize.ipynb](notebooks/ViT_Maize.ipynb) | [maize_model.pth](weights/maize_model.pth) |
| Tomato | [ViT_Tomato.ipynb](notebooks/ViT_Tomato.ipynb) | [tomato_model.pth](weights/tomato_model.pth) |

## Model files and settings

The router uses `crop_router_model.pth`. The four classifiers use `cashwe_model.pth`, `cassava_model.pth`, `maize_model.pth` and `tomato_model.pth`. The cashew filename and the training labels `gumosis`, `grasshoper` and `verticulium wilt` preserve the original spellings. Use a separate mapping for display names in a mobile client.

All five trained checkpoints are included in `weights/` with their SHA-256 hashes and class mappings in `manifest.json`. When replacing a model, update its filename, SHA-256 digest and index-ordered labels together. Use `shasum -a 256 weights/*.pth` on macOS to check hashes. Missing, swapped or incompatible weights stop startup.

| Environment variable | Default | Purpose |
| --- | --- | --- |
| `PLANT_DB_CONFIG` | Unset for standalone inference | Private MySQL configuration file for authentication and history |
| `PLANT_WEIGHTS_DIR` | Project's `weights/` | Folder containing all five checkpoints and the manifest |
| `PLANT_MAX_UPLOAD_BYTES` | 10485760 | 10 MiB per file, with 64 KiB more allowed for the multipart envelope |
| `PLANT_MAX_PIXELS` | 25000000 | Pixel count before resizing |
| `PLANT_CPU_THREADS` | 2 | PyTorch CPU threads per operation |
| `PLANT_MAX_CONCURRENT` | 2 | Maximum simultaneous decode and inference jobs per worker |

## Verification

```sh
.venv/bin/python -m pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

See the [backend file guide](ARCHITECTURE.md) for service responsibilities and the MySQL tables.
