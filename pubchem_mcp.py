"""
PubChem MCP Server
==================
Provides LLM access to PubChem's PUG REST API for chemical property lookup,
hazard/GHS classification, safety data, and compound search.

API base: https://pubchem.ncbi.nlm.nih.gov/rest/pug
Rate limit: max 5 requests/second (enforced internally with asyncio.sleep)
"""

import asyncio
import json
from typing import Optional
import httpx
from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel, Field, field_validator, ConfigDict

# ─────────────────────────────────────────────
# Server init
# ─────────────────────────────────────────────
mcp = FastMCP("pubchem_mcp")

# ─────────────────────────────────────────────
# Constants
# ─────────────────────────────────────────────
BASE_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug"
PUG_VIEW_URL = "https://pubchem.ncbi.nlm.nih.gov/rest/pug_view"
REQUEST_DELAY = 0.25  # 4 req/s — safely under 5/s limit
TIMEOUT = 15.0

# ─────────────────────────────────────────────
# Shared HTTP client
# ─────────────────────────────────────────────
_client: Optional[httpx.AsyncClient] = None

async def _get_client() -> httpx.AsyncClient:
    global _client
    if _client is None or _client.is_closed:
        _client = httpx.AsyncClient(timeout=TIMEOUT)
    return _client


# ─────────────────────────────────────────────
# Core helpers
# ─────────────────────────────────────────────
async def _get(url: str, params: dict = None) -> dict | str:
    """Make a rate-limited GET request. Returns parsed JSON or raw text."""
    await asyncio.sleep(REQUEST_DELAY)
    client = await _get_client()
    resp = client.get(url, params=params)
    resp = await resp
    resp.raise_for_status()
    ct = resp.headers.get("content-type", "")
    if "json" in ct:
        return resp.json()
    return resp.text


def _handle_error(e: Exception) -> str:
    """Consistent, actionable error messages."""
    if isinstance(e, httpx.HTTPStatusError):
        if e.response.status_code == 404:
            return "Error: Compound not found. Check the name, CID, or CAS number and try again."
        if e.response.status_code == 400:
            return "Error: Bad request — verify your input format (name, CID, SMILES, InChIKey)."
        if e.response.status_code == 429:
            return "Error: Rate limit hit. Wait a moment and retry."
        return f"Error: PubChem API returned status {e.response.status_code}."
    if isinstance(e, httpx.TimeoutException):
        return "Error: Request timed out. PubChem may be slow — try again."
    return f"Error: {type(e).__name__}: {e}"


async def _resolve_to_cid(identifier: str, id_type: str) -> int:
    """
    Resolve any identifier (name, CID, CAS, InChIKey, SMILES) to a PubChem CID.

    id_type options: 'name', 'cid', 'cas', 'inchikey', 'smiles'
    """
    if id_type == "cid":
        return int(identifier)

    type_map = {
        "name": "name",
        "cas": "name",       # PubChem resolves CAS via name search
        "inchikey": "inchikey",
        "smiles": "smiles",
    }
    pug_input = type_map.get(id_type, "name")
    url = f"{BASE_URL}/compound/{pug_input}/{identifier}/cids/JSON"
    data = await _get(url)
    cids = data["IdentifierList"]["CID"]
    if not cids:
        raise ValueError(f"No CID found for {id_type}={identifier}")
    return cids[0]


def _fmt_section(title: str, value) -> str:
    if value is None or value == "" or value == []:
        return ""
    return f"**{title}:** {value}\n"


# ─────────────────────────────────────────────
# Input models
# ─────────────────────────────────────────────
class CompoundInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    identifier: str = Field(
        ...,
        description="Chemical identifier. Examples: 'acetone', '67-64-1' (CAS), '887' (CID), 'InChIKey=CSCPPACGZOOCGX-UHFFFAOYSA-N', 'CC(C)=O' (SMILES).",
        min_length=1,
        max_length=500,
    )
    id_type: str = Field(
        default="name",
        description="Type of identifier: 'name' (IUPAC name or common name), 'cid' (PubChem CID integer), 'cas' (CAS registry number), 'inchikey', or 'smiles'.",
    )

    @field_validator("id_type")
    @classmethod
    def validate_id_type(cls, v: str) -> str:
        allowed = {"name", "cid", "cas", "inchikey", "smiles"}
        v = v.lower().strip()
        if v not in allowed:
            raise ValueError(f"id_type must be one of: {', '.join(sorted(allowed))}")
        return v


class SearchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    query: str = Field(..., description="Text search query, e.g. 'flammable solvents', 'benzene derivatives'.", min_length=1, max_length=300)
    max_results: int = Field(default=10, description="Maximum number of CIDs to return (1–20).", ge=1, le=20)


# ─────────────────────────────────────────────
# Tool 1 — Compound summary
# ─────────────────────────────────────────────
@mcp.tool(
    name="pubchem_get_compound_summary",
    annotations={
        "title": "Get PubChem Compound Summary",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def pubchem_get_compound_summary(params: CompoundInput) -> str:
    """
    Retrieve a concise compound summary from PubChem: CID, IUPAC name, molecular formula,
    molecular weight, canonical SMILES, InChIKey, and synonyms.

    Useful as the first call to confirm what compound you're working with before pulling
    more detailed data (properties, hazards, etc.).

    Args:
        params (CompoundInput): identifier + id_type

    Returns:
        str: Markdown-formatted compound summary including CID, formula, MW, SMILES, InChIKey.
    """
    try:
        cid = await _resolve_to_cid(params.identifier, params.id_type)

        # Fetch core properties in one shot
        props = [
            "IUPACName", "MolecularFormula", "MolecularWeight",
            "CanonicalSMILES", "InChIKey", "XLogP", "TPSA",
            "HBondDonorCount", "HBondAcceptorCount", "RotatableBondCount",
        ]
        url = f"{BASE_URL}/compound/cid/{cid}/property/{','.join(props)}/JSON"
        data = await _get(url)
        p = data["PropertyTable"]["Properties"][0]

        # Synonyms (top 5)
        syn_url = f"{BASE_URL}/compound/cid/{cid}/synonyms/JSON"
        syn_data = await _get(syn_url)
        syns = syn_data.get("InformationList", {}).get("Information", [{}])[0].get("Synonym", [])
        top_syns = syns[:5]

        lines = [
            f"# PubChem Compound: CID {cid}\n",
            _fmt_section("IUPAC Name", p.get("IUPACName")),
            _fmt_section("Molecular Formula", p.get("MolecularFormula")),
            _fmt_section("Molecular Weight", f"{p.get('MolecularWeight')} g/mol"),
            _fmt_section("Canonical SMILES", p.get("CanonicalSMILES")),
            _fmt_section("InChIKey", p.get("InChIKey")),
            _fmt_section("XLogP (lipophilicity)", p.get("XLogP")),
            _fmt_section("TPSA (Å²)", p.get("TPSA")),
            _fmt_section("H-Bond Donors", p.get("HBondDonorCount")),
            _fmt_section("H-Bond Acceptors", p.get("HBondAcceptorCount")),
            _fmt_section("Rotatable Bonds", p.get("RotatableBondCount")),
            _fmt_section("Common Synonyms", ", ".join(top_syns) if top_syns else None),
            f"\n🔗 https://pubchem.ncbi.nlm.nih.gov/compound/{cid}",
        ]
        return "".join(l for l in lines if l)

    except Exception as e:
        return _handle_error(e)


# ─────────────────────────────────────────────
# Tool 2 — Safety & GHS hazard data
# ─────────────────────────────────────────────
@mcp.tool(
    name="pubchem_get_safety_hazard",
    annotations={
        "title": "Get GHS Hazard and Safety Data",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def pubchem_get_safety_hazard(params: CompoundInput) -> str:
    """
    Retrieve GHS hazard classification, H-statements, P-statements, signal word,
    flash point, LEL/UEL (flammability limits), and exposure limits (TLV/PEL/IDLH)
    from PubChem's Safety and Hazards section.

    This is the core tool for chemical safety assessment and process hazard analysis (PHA).

    Args:
        params (CompoundInput): identifier + id_type

    Returns:
        str: Markdown-formatted safety report with GHS codes, H/P statements,
             flash point, flammability limits, and occupational exposure limits.

    Schema:
        {
          "cid": int,
          "ghs_hazard_codes": ["H225", "H302", ...],
          "h_statements": ["H225: Highly flammable liquid and vapour", ...],
          "p_statements": ["P210: Keep away from heat sources", ...],
          "signal_word": "Danger" | "Warning" | null,
          "flash_point": "str or null",
          "lel": "str or null",
          "uel": "str or null",
          "tlv_twa": "str or null",
          "idlh": "str or null"
        }
    """
    try:
        cid = await _resolve_to_cid(params.identifier, params.id_type)

        # PUG View gives the full structured data page
        url = f"{PUG_VIEW_URL}/data/compound/{cid}/JSON?heading=Safety+and+Hazards"
        data = await _get(url)

        # Navigate the nested PUG View structure
        record = data.get("Record", {})
        sections = record.get("Section", [])

        # ── Extract helpers ──────────────────────────────────────────────
        def find_section(sections, name):
            for s in sections:
                if name.lower() in s.get("TOCHeading", "").lower():
                    return s
                sub = find_section(s.get("Section", []), name)
                if sub:
                    return sub
            return None

        def extract_strings(section) -> list[str]:
            results = []
            if not section:
                return results
            for info in section.get("Information", []):
                val = info.get("Value", {})
                for sv in val.get("StringWithMarkup", []):
                    s = sv.get("String", "").strip()
                    if s:
                        results.append(s)
            return results

        ghs_section = find_section(sections, "GHS Classification")
        haz_codes = []
        h_stmts = []
        p_stmts = []
        signal_word = None

        if ghs_section:
            for info in ghs_section.get("Information", []):
                name = info.get("Name", "")
                val = info.get("Value", {})
                strings = [sv.get("String", "") for sv in val.get("StringWithMarkup", [])]

                if "signal" in name.lower():
                    signal_word = strings[0] if strings else None
                elif "hazard statement" in name.lower() or "h statement" in name.lower():
                    for s in strings:
                        h_stmts.append(s)
                        # Extract code from "H225: Highly flammable..."
                        code = s.split(":")[0].strip()
                        if code.startswith("H"):
                            haz_codes.append(code)
                elif "precautionary" in name.lower() or "p statement" in name.lower():
                    p_stmts.extend(strings)

        # Flash point
        fp_section = find_section(sections, "Flash Point")
        flash_point = extract_strings(fp_section)

        # LEL / UEL
        lel_section = find_section(sections, "Lower Explosive Limit")
        uel_section = find_section(sections, "Upper Explosive Limit")
        lel = extract_strings(lel_section)
        uel = extract_strings(uel_section)

        # Exposure limits
        exp_section = find_section(sections, "Exposure Limits")
        exp_strings = extract_strings(exp_section)

        # ── Format output ────────────────────────────────────────────────
        lines = [f"# Safety & Hazard Data: CID {cid}\n\n"]

        if signal_word:
            lines.append(f"⚠️ **Signal Word:** {signal_word}\n\n")

        if haz_codes:
            lines.append(f"**GHS Hazard Codes:** {', '.join(sorted(set(haz_codes)))}\n\n")

        if h_stmts:
            lines.append("## H-Statements (Hazard)\n")
            for h in h_stmts:
                lines.append(f"- {h}\n")
            lines.append("\n")

        if p_stmts:
            lines.append("## P-Statements (Precautionary)\n")
            for p in p_stmts[:10]:  # cap at 10 to avoid bloat
                lines.append(f"- {p}\n")
            lines.append("\n")

        if flash_point:
            lines.append(f"**Flash Point:** {'; '.join(flash_point[:2])}\n")
        if lel:
            lines.append(f"**LEL (Lower Explosive Limit):** {'; '.join(lel[:2])}\n")
        if uel:
            lines.append(f"**UEL (Upper Explosive Limit):** {'; '.join(uel[:2])}\n")

        if exp_strings:
            lines.append("\n## Occupational Exposure Limits\n")
            for e in exp_strings[:8]:
                lines.append(f"- {e}\n")

        lines.append(f"\n🔗 https://pubchem.ncbi.nlm.nih.gov/compound/{cid}#section=Safety-and-Hazards")

        if len(lines) < 3:
            return f"No GHS/safety data found for CID {cid}. Try checking the PubChem page directly."

        return "".join(lines)

    except Exception as e:
        return _handle_error(e)


# ─────────────────────────────────────────────
# Tool 3 — Physical & thermodynamic properties
# ─────────────────────────────────────────────
@mcp.tool(
    name="pubchem_get_physical_properties",
    annotations={
        "title": "Get Physical and Thermodynamic Properties",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def pubchem_get_physical_properties(params: CompoundInput) -> str:
    """
    Retrieve experimental physical and thermodynamic property data from PubChem:
    boiling point, melting point, density, solubility, vapor pressure, log Kow, heat of combustion,
    refractive index, and more.

    These are sourced from PubChem's experimental property annotations (PUG View).

    Args:
        params (CompoundInput): identifier + id_type

    Returns:
        str: Markdown report of available experimental physical properties with source references.

    Schema:
        {
          "cid": int,
          "properties": {
            "Boiling Point": "56.05 °C",
            "Melting Point": "-94.9 °C",
            "Density": "0.791 g/mL at 25 °C",
            "Vapor Pressure": "184 mmHg at 20 °C",
            "Solubility": "Miscible with water",
            ...
          }
        }
    """
    try:
        cid = await _resolve_to_cid(params.identifier, params.id_type)
        url = f"{PUG_VIEW_URL}/data/compound/{cid}/JSON?heading=Experimental+Properties"
        data = await _get(url)

        record = data.get("Record", {})
        sections = record.get("Section", [])

        target_props = [
            "Boiling Point", "Melting Point", "Flash Point", "Density",
            "Vapor Pressure", "Solubility", "LogP", "Heat of Combustion",
            "Refractive Index", "Viscosity", "Surface Tension",
            "Auto-Ignition Temperature", "Decomposition",
        ]

        def find_all_sections(sections, targets):
            found = {}
            for s in sections:
                heading = s.get("TOCHeading", "")
                for t in targets:
                    if t.lower() in heading.lower():
                        found[t] = s
                sub = find_all_sections(s.get("Section", []), targets)
                found.update(sub)
            return found

        def extract_first_value(section) -> str:
            if not section:
                return ""
            for info in section.get("Information", []):
                val = info.get("Value", {})
                strings = [sv.get("String", "") for sv in val.get("StringWithMarkup", [])]
                if strings:
                    return strings[0]
            return ""

        prop_sections = find_all_sections(sections, target_props)

        lines = [f"# Physical & Thermodynamic Properties: CID {cid}\n\n"]
        found_any = False

        for prop in target_props:
            if prop in prop_sections:
                val = extract_first_value(prop_sections[prop])
                if val:
                    lines.append(f"**{prop}:** {val}\n")
                    found_any = True

        if not found_any:
            return (
                f"No experimental physical property data found for CID {cid}. "
                f"PubChem may have limited coverage for this compound.\n"
                f"🔗 https://pubchem.ncbi.nlm.nih.gov/compound/{cid}#section=Experimental-Properties"
            )

        lines.append(
            f"\n🔗 https://pubchem.ncbi.nlm.nih.gov/compound/{cid}#section=Experimental-Properties"
        )
        return "".join(lines)

    except Exception as e:
        return _handle_error(e)


# ─────────────────────────────────────────────
# Tool 4 — Compound search by name/text
# ─────────────────────────────────────────────
@mcp.tool(
    name="pubchem_search_compounds",
    annotations={
        "title": "Search PubChem Compounds by Name",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": False,
        "openWorldHint": True,
    },
)
async def pubchem_search_compounds(params: SearchInput) -> str:
    """
    Search PubChem for compounds matching a name or keyword. Returns a list of
    matching CIDs with their IUPAC names, molecular formulas, and molecular weights.

    Useful for exploring a chemical class or finding the correct compound before
    doing detailed lookups.

    Args:
        params (SearchInput): query string and max_results (1–20)

    Returns:
        str: Markdown table of matching compounds with CID, name, formula, and MW.

    Schema:
        {
          "query": str,
          "results": [
            {"cid": int, "iupac_name": str, "formula": str, "mw": float},
            ...
          ]
        }
    """
    try:
        # Step 1: get matching CIDs
        url = f"{BASE_URL}/compound/name/{params.query}/cids/JSON"
        data = await _get(url)
        cids = data["IdentifierList"]["CID"][: params.max_results]

        if not cids:
            return f"No compounds found for query: '{params.query}'"

        # Step 2: batch property fetch
        cid_str = ",".join(str(c) for c in cids)
        props_url = f"{BASE_URL}/compound/cid/{cid_str}/property/IUPACName,MolecularFormula,MolecularWeight/JSON"
        props_data = await _get(props_url)
        props_list = props_data["PropertyTable"]["Properties"]

        lines = [f"# PubChem Search Results: '{params.query}'\n\n"]
        lines.append(f"Found {len(props_list)} compound(s):\n\n")
        lines.append("| CID | IUPAC Name | Formula | MW (g/mol) |\n")
        lines.append("|-----|-----------|---------|------------|\n")

        for p in props_list:
            cid = p.get("CID", "?")
            name = p.get("IUPACName", "N/A")
            formula = p.get("MolecularFormula", "N/A")
            mw = p.get("MolecularWeight", "N/A")
            lines.append(f"| {cid} | {name} | {formula} | {mw} |\n")

        lines.append(f"\n💡 Use `pubchem_get_compound_summary` with `id_type='cid'` to get details on any CID above.")
        return "".join(lines)

    except Exception as e:
        return _handle_error(e)


# ─────────────────────────────────────────────
# Tool 5 — Batch property fetch (multiple CIDs)
# ─────────────────────────────────────────────

class BatchInput(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, validate_assignment=True, extra="forbid")

    cids: list[int] = Field(
        ...,
        description="List of PubChem CIDs to fetch properties for (max 20). Example: [887, 180, 3672].",
        min_length=1,
        max_length=20,
    )
    properties: list[str] = Field(
        default=["MolecularFormula", "MolecularWeight", "XLogP", "TPSA", "CanonicalSMILES"],
        description=(
            "List of property names to retrieve. Valid options include: "
            "MolecularFormula, MolecularWeight, XLogP, TPSA, HBondDonorCount, "
            "HBondAcceptorCount, RotatableBondCount, CanonicalSMILES, InChIKey, "
            "IUPACName, Complexity, HeavyAtomCount."
        ),
        max_length=12,
    )


@mcp.tool(
    name="pubchem_batch_properties",
    annotations={
        "title": "Batch Fetch Properties for Multiple Compounds",
        "readOnlyHint": True,
        "destructiveHint": False,
        "idempotentHint": True,
        "openWorldHint": True,
    },
)
async def pubchem_batch_properties(params: BatchInput) -> str:
    """
    Fetch selected computed molecular properties for a list of PubChem CIDs in a single request.
    Returns a markdown table comparing compounds side-by-side.

    Ideal for comparing a set of chemicals (e.g. for solvent selection, process design,
    or hazard ranking).

    Args:
        params (BatchInput):
            - cids (list[int]): 1–20 PubChem CIDs
            - properties (list[str]): property names to retrieve

    Returns:
        str: Markdown table with one row per compound and one column per property.
    """
    try:
        cid_str = ",".join(str(c) for c in params.cids)
        prop_str = ",".join(params.properties)
        url = f"{BASE_URL}/compound/cid/{cid_str}/property/{prop_str}/JSON"
        data = await _get(url)
        props_list = data["PropertyTable"]["Properties"]

        # Build header
        cols = ["CID"] + params.properties
        header = "| " + " | ".join(cols) + " |"
        divider = "|" + "|".join(["---"] * len(cols)) + "|"

        rows = [header, divider]
        for p in props_list:
            row = [str(p.get("CID", "?"))]
            for prop in params.properties:
                row.append(str(p.get(prop, "N/A")))
            rows.append("| " + " | ".join(row) + " |")

        lines = [
            f"# Batch Property Table ({len(props_list)} compounds)\n\n",
            "\n".join(rows),
            f"\n\n💡 Properties shown: {', '.join(params.properties)}",
        ]
        return "".join(lines)

    except Exception as e:
        return _handle_error(e)


# ─────────────────────────────────────────────
# Entry point
# ─────────────────────────────────────────────
if __name__ == "__main__":
    mcp.run()
