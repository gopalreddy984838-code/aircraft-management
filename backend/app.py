
"""
AI Credits-powered FastAPI backend for the aircraft maintenance platform.

Endpoints:
1. Health check
2. Aircraft analytics from an uploaded Excel file
3. Maintenance prediction using AI Credits GPT-4o-mini
"""

from __future__ import annotations

import logging
import os
import tempfile

from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from src.aircraft_maintenance.bedrock_maintenance_analyzer import (
    AircraftMaintenanceAnalyzer,
)
from src.aircraft_maintenance.engineering_analytics import (
    AircraftEngineeringAnalytics,
)

# Load environment variables
load_dotenv()

logger = logging.getLogger(__name__)

app = FastAPI(
    title="Aircraft Maintenance API",
    version="1.0.0",
    description=(
        "Aircraft engineering analytics and AI-powered maintenance reporting"
    ),
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/")
def root() -> dict[str, str]:
    """Root endpoint."""

    return {
        "status": "ok",
        "service": "aircraft-maintenance-api",
        "message": "Backend is running",
    }


@app.get("/testing/health")
def health_check() -> dict[str, str]:
    """Health check endpoint."""

    return {
        "status": "ok",
        "service": "aircraft-maintenance-api",
    }


@app.post("/aircraft/analytics")
async def aircraft_analytics(
    excel_file: UploadFile = File(...),
) -> dict[str, Any]:
    """Generate engineering analytics from an uploaded Excel file."""

    if not excel_file.filename:
        raise HTTPException(
            status_code=400,
            detail="Please upload an Excel file.",
        )

    if not excel_file.filename.lower().endswith((".xlsx", ".xls")):
        raise HTTPException(
            status_code=400,
            detail="Please upload a valid Excel file (.xlsx or .xls).",
        )

    temp_path: str | None = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=Path(excel_file.filename).suffix,
        ) as temp_file:

            content = await excel_file.read()

            if not content:
                raise HTTPException(
                    status_code=400,
                    detail="Uploaded Excel file is empty.",
                )

            temp_file.write(content)
            temp_path = temp_file.name

        analytics = AircraftEngineeringAnalytics(
            excel_path=temp_path,
            sheet_name=0,
        )

        analytics.load_dataset()

        aircraft_list = analytics.list_aircraft()

        if not aircraft_list:
            raise ValueError(
                "No aircraft data found in the uploaded file."
            )

        first_aircraft = aircraft_list[0]

        summary = analytics.generate_summary(
            aircraft_id=first_aircraft,
            history_window=10,
        )

        return {
            "message": "Analytics generated successfully",
            "aircraft_id": first_aircraft,
            "summary": summary.to_dict(),
        }

    except HTTPException:
        raise

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Aircraft analytics failed")

        raise HTTPException(
            status_code=500,
            detail="Aircraft analytics processing failed.",
        ) from exc

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


@app.post("/aircraft/maintenance-prediction")
def maintenance_prediction(
    payload: dict[str, Any],
) -> dict[str, Any]:
    """
    Generate a maintenance prediction report using AI Credits GPT-4o-mini.
    """

    if not isinstance(payload, dict) or not payload:
        raise HTTPException(
            status_code=400,
            detail="Please provide valid engineering analytics.",
        )

    # Extract engineering analytics
    if isinstance(payload.get("summary"), dict):
        engineering_json = payload["summary"]

    elif isinstance(payload.get("engineering_json"), dict):
        engineering_json = payload["engineering_json"]

    else:
        engineering_json = payload

    if not engineering_json:
        raise HTTPException(
            status_code=400,
            detail="The analytics payload is empty or invalid.",
        )

    # Maintenance manual location
    base_dir = Path(__file__).resolve().parent

    manual_pdf_path = (
        base_dir
        / "data"
        / "AeroTech_ATX200_Maintenance_Manual.pdf"
    )

    if not manual_pdf_path.exists():
        raise HTTPException(
            status_code=404,
            detail=f"Maintenance manual not found: {manual_pdf_path}",
        )

    try:
        # AI Credits configuration
        ai_credits_api_key = os.getenv("AI_CREDITS_API_KEY")

        ai_credits_base_url = os.getenv("AI_CREDITS_BASE_URL")

        ai_credits_model = os.getenv(
            "AI_CREDITS_MODEL",
            "gpt-4o-mini",
        )

        # Validate environment configuration
        if not ai_credits_api_key:
            raise ValueError(
                "AI_CREDITS_API_KEY is missing. "
                "Configure it in your backend .env file."
            )

        if not ai_credits_base_url:
            raise ValueError(
                "AI_CREDITS_BASE_URL is missing. "
                "Configure your AI Credits API base URL."
            )

        logger.info(
            "Initializing AI Credits maintenance analyzer: %s",
            ai_credits_model,
        )

        # Initialize analyzer
        # The analyzer creates its OpenAI-compatible client using
        # AI_CREDITS_API_KEY and AI_CREDITS_BASE_URL.
        analyzer = AircraftMaintenanceAnalyzer(
            model_id=ai_credits_model,
            manual_pdf_path=manual_pdf_path,
            temperature=0.2,
            max_tokens=2000,
        )

        # Generate maintenance report
        report = analyzer.analyze(engineering_json)

        return {
            "success": True,
            "provider": "AI Credits",
            "model": ai_credits_model,
            "report": report,
        }

    except FileNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("AI maintenance prediction failed")

        raise HTTPException(
            status_code=500,
            detail="AI maintenance prediction failed. Check backend logs.",
        ) from exc


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
    )
