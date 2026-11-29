"""
Experience and Qualification Extraction and Assessment Module.
Fulfills Section 2.C and Section 3 of CampusPe Technical Assignment.
"""

import re
from typing import Dict, Any, Optional, Tuple

DEGREE_LEVELS = {
    "phd": 4,
    "doctorate": 4,
    "master": 3,
    "m.tech": 3,
    "mtech": 3,
    "ms": 3,
    "m.s.": 3,
    "mba": 3,
    "mca": 3,
    "bachelor": 2,
    "b.tech": 2,
    "btech": 2,
    "be": 2,
    "b.e.": 2,
    "bs": 2,
    "b.s.": 2,
    "bca": 2,
    "degree": 2,
    "diploma": 1,
    "associate": 1,
    "high school": 0
}


class ExperienceExtractor:
    """Extracts years of experience and academic qualification levels."""

    def extract_years_experience(self, text: str) -> float:
        """
        Extract total estimated years of experience from text.
        Searches for explicit statements (e.g. '5+ years of experience', '3 years in IT')
        and date ranges (e.g. '2018 - 2023').
        """
        if not text:
            return 0.0

        text_lower = text.lower()
        years_found = []

        # Pattern 1: Explicit years of experience (e.g. '5+ years of experience', '6 yrs', '3+ yrs exp.')
        exp_patterns = [
            r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)(?:\s+of)?(?:\s+(?:relevant|professional|hands-on|industry))?\s*(?:experience|exp\.?)',
            r'(?:experience|exp\.?)\s*(?:of|:)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)',
            r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s+in\s+[a-zA-Z]+',
            r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:exp\.?|experience)'
        ]

        for p in exp_patterns:
            matches = re.findall(p, text_lower)
            for m in matches:
                try:
                    val = float(m)
                    if 0.5 <= val <= 40:  # Sensible human career range
                        years_found.append(val)
                except ValueError:
                    pass

        # If explicit statement found, take the maximum mentioned career duration
        if years_found:
            return max(years_found)

        # Pattern 2: Aggregate year ranges (e.g. '2018 - 2022' or '2019 to Present')
        current_year = 2026
        range_pattern = r'\b(20\d{2}|19\d{2})\s*(?:-|–|to)\s*(20\d{2}|19\d{2}|present|current)\b'
        ranges = re.findall(range_pattern, text_lower)

        total_span = 0.0
        for start_str, end_str in ranges:
            start_yr = int(start_str)
            end_yr = current_year if end_str in ['present', 'current'] else int(end_str)
            span = max(0, min(10, end_yr - start_yr))
            total_span += span

        if total_span > 0:
            return min(35.0, total_span)

        return 0.0

    def extract_required_experience(self, jd_text: str) -> float:
        """Extract minimum years of experience required by the Job Description."""
        if not jd_text:
            return 0.0

        jd_lower = jd_text.lower()
        patterns = [
            r'(?:minimum|at least|req(?:uired)?)\s*(?:of)?\s*(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)',
            r'(\d+(?:\.\d+)?)\s*(?:-|to)\s*\d+\s*(?:years?|yrs?)\s*(?:of)?\s*experience',
            r'(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\s*(?:of)?\s*(?:relevant|hands-on)?\s*experience'
        ]

        for p in patterns:
            match = re.search(p, jd_lower)
            if match:
                try:
                    val = float(match.group(1))
                    if 0.5 <= val <= 25:
                        return val
                except ValueError:
                    pass

        return 0.0  # Default: entry-level / unspecified

    def extract_degree_level(self, text: str) -> Tuple[int, str]:
        """Extract highest degree level found and its label."""
        if not text:
            return (0, "Not Specified")

        text_lower = text.lower()
        highest_level = 0
        highest_label = "Not Specified"

        for term, level in DEGREE_LEVELS.items():
            pattern = r'\b' + re.escape(term) + r'\b'
            if re.search(pattern, text_lower):
                if level > highest_level:
                    highest_level = level
                    highest_label = term.capitalize()

        return (highest_level, highest_label)

    def assess_experience_and_qualifications(self, resume_text: str, jd_text: str) -> Dict[str, Any]:
        """
        Provide detailed assessment of candidate experience vs job requirement.
        """
        cand_exp = self.extract_years_experience(resume_text)
        req_exp = self.extract_required_experience(jd_text)
        gap = round(cand_exp - req_exp, 1)

        cand_deg_level, cand_deg_name = self.extract_degree_level(resume_text)
        req_deg_level, req_deg_name = self.extract_degree_level(jd_text)

        exp_satisfied = (cand_exp >= req_exp) if req_exp > 0 else True
        deg_satisfied = (cand_deg_level >= req_deg_level) if req_deg_level > 0 else True

        if req_exp == 0:
            exp_status = f"Candidate has ~{cand_exp:.1f} years of experience (No strict requirement specified)."
        elif exp_satisfied:
            exp_status = f"Meets experience requirement: ~{cand_exp:.1f} years vs {req_exp:.1f} years required (+{gap} yrs)."
        else:
            exp_status = f"Experience gap identified: ~{cand_exp:.1f} years vs {req_exp:.1f} years required ({gap} yrs)."

        if req_deg_level == 0:
            deg_status = f"Qualification: {cand_deg_name} (No strict degree requirement specified)."
        elif deg_satisfied:
            deg_status = f"Meets qualification: {cand_deg_name} satisfies required {req_deg_name}."
        else:
            deg_status = f"Qualification mismatch: {cand_deg_name} may not satisfy required {req_deg_name}."

        return {
            "candidate_experience_years": cand_exp,
            "required_experience_years": req_exp,
            "experience_gap_years": gap,
            "experience_satisfied": exp_satisfied,
            "experience_summary": exp_status,
            "candidate_qualification": cand_deg_name,
            "required_qualification": req_deg_name,
            "qualification_satisfied": deg_satisfied,
            "qualification_summary": deg_status
        }
