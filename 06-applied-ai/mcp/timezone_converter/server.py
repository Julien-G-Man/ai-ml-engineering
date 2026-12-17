import os
import sqlite3
from contextlib import closing
from pathlib import Path

import requests
from dotenv import load_dotenv
from mcp.server import FastMCP

SERVER_DIRECTORY = Path(__file__).resolve().parent
DATABASE_FILE = SERVER_DIRECTORY / "timezones.db"
LOCATIONS_FILE = SERVER_DIRECTORY / "locations.txt"
TIMEZONE_API_URL = "https://api.opentimezone.com/convert"

load_dotenv()
mcp = FastMCP("Timezone Converter")


# Database access
def _read_timezones(query: str, parameters: tuple = ()) -> str:
    try:
        with closing(sqlite3.connect(DATABASE_FILE)) as connection:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(query, parameters).fetchall()
        return "\n".join(row["timezone"] for row in rows)
    except sqlite3.Error as error:
        return f"Error: {error}"


# Resources
@mcp.resource("db://timezones")
def get_locations_from_db() -> str:
    """Return all supported timezones from the database."""
    return _read_timezones("SELECT timezone FROM locations")


@mcp.resource("locations://text")
def get_locations() -> str:
    """Read the optional locations text file."""
    try:
        return LOCATIONS_FILE.read_text(encoding="utf-8")
    except FileNotFoundError:
        return f"File not found: {LOCATIONS_FILE}"


# Tools
@mcp.tool()
def lookup_locations(prefix: str) -> str:
    """Find timezones that contain the given prefix."""
    return _read_timezones(
        "SELECT timezone FROM locations WHERE timezone LIKE ? LIMIT 50",
        (f"%{prefix}%",),
    )


@mcp.tool()
def convert_timezone(datetime: str, from_timezone: str, to_timezone: str) -> str:
    """Convert an ISO datetime from one timezone to another."""
    headers = {"Content-Type": "application/json"}
    api_key = os.getenv("TIMEZONE_API_KEY")
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    payload = {
        "dateTime": datetime,
        "fromTimeZone": from_timezone,
        "toTimeZone": to_timezone,
    }

    try:
        response = requests.post(
            TIMEZONE_API_URL,
            json=payload,
            headers=headers,
            timeout=10,
        )
        response.raise_for_status()
        converted = response.json().get("dateTime", "N/A")
        return f"Time in {to_timezone}: {converted}"
    except requests.exceptions.RequestException as error:
        return f"Error converting timezone: {error}"


# Prompt
@mcp.prompt(title="Timezone Conversation")
def convert_timezone_prompt(user_input: str) -> str:
    return f"""You are a timezone conversation engine.

Your task is to:
1. Extract the source datetime...

Rules:
  - If the date is ambiguous (e.g., "next Friday"), resolve it
    relative to the provided datetime.
  - If the input cannot be resolved confidently, seek clarification.

User's timezone conversion request: {user_input}"""


if __name__ == "__main__":
    mcp.run(transport="stdio")
