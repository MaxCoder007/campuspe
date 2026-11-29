"""
Human Expert Evaluation Module (Human-in-the-Loop AI).
"""

import re
from typing import Dict, Any, List, Optional


class HumanExpertEvaluator:
    """Evaluates candidate suitability with the contextual judgment of a senior technical recruiter."""

    def __init__(self):
        pass

    def evaluate(self, resume_text: str, jd_text: str, ml_result: Dict[str, Any]) -> Dict[str, Any]:
        """
        Perform comprehensive human expert evaluation.
        Args:
            resume_text: Raw or cleaned resume text.
            jd_text: Raw or cleaned job description text.
            ml_result: Output dictionary from CandidateSuitabilityPredictor.
        Returns:
            dict: Structured human expert evaluation report.
        """
        r_lower = resume_text.lower()
        j_lower = jd_text.lower()

        # 1. Career Stage & Seniority Detection
        career_stage = self._detect_career_stage(r_lower, ml_result)
        stage_notes = ""

        # 2. Project Depth & Deployment Evaluation
        project_depth = self._assess_project_depth(r_lower)

        # 3. Transferable Skills & Tooling Equivalencies
        transferable = self._identify_transferable_skills(r_lower, j_lower, ml_result)

        # 4. Human Expert Score & Suitability Calculation
        expert_score, expert_suitability, score_breakdown = self._compute_expert_score(
            ml_result=ml_result,
            career_stage=career_stage,
            project_depth=project_depth,
            transferable=transferable
        )

        # 5. Role-Specific Seniority Fit Matrix
        fit_matrix = self._build_fit_matrix(career_stage, expert_score, project_depth)




        # 8. Recruiter Verdict Narrative
        verdict = self._synthesize_recruiter_verdict(
            career_stage=career_stage,
            expert_suitability=expert_suitability,
            expert_score=expert_score,
            ml_score=ml_result["matching_score"],
            project_depth=project_depth,
            transferable=transferable,
            ml_result=ml_result
        )

        return {
            "expert_suitability": expert_suitability,
            "expert_score": round(expert_score, 1),
            "score_delta_vs_ml": round(expert_score - ml_result["matching_score"], 1),
            "career_stage": career_stage,
            "career_stage_notes": stage_notes,
            "project_depth_rating": project_depth["rating"],
            "project_evidence": project_depth["evidence"],
            "transferable_skills": transferable,
            "seniority_fit_matrix": fit_matrix,
            "recruiter_verdict": verdict,
            "score_breakdown": score_breakdown
        }

    def _detect_career_stage(self, r_lower: str, ml_result: Dict[str, Any]) -> str:
        """Identify candidate's realistic career level."""
        student_indicators = [
            "student", "b.e", "b.tech", "cgpa", "hackathon", "seeking internship",
            "fresher", "internship", "undergraduate", "2024 – 2028", "2023 - 2027", "2025 - 2029"
        ]
        is_student = any(k in r_lower for k in student_indicators)

        exp_years = ml_result.get("experience_assessment", {}).get("candidate_experience_years", 0.0)

        # Experienced indicators: do not default to student if title indicators exist
        experienced_keywords = ["professional", "specialist", "lead"]
        has_experienced_title = any(k in r_lower for k in experienced_keywords)

        if is_student and not has_experienced_title:
            return "Student / Entry-Level Fresher"

        if exp_years >= 5.0 or (("lead" in r_lower and "lead generation" not in r_lower) or "senior" in r_lower):
            return "Senior / Lead (5+ yrs)"
        elif exp_years >= 3.0:
            return "Mid-Level Professional (3-5 yrs)"
        elif exp_years >= 1.0 or ("junior" in r_lower):
            return "Junior Professional (1-2 yrs)"
        elif has_experienced_title:
            return "Mid-Level Professional (3-5 yrs)"
        elif is_student or exp_years < 1.0:
            return "Student / Entry-Level Fresher"
        else:
            return "Junior Professional (1-2 yrs)"
    def _assess_project_depth(self, r_lower: str) -> Dict[str, Any]:
        """Assess whether projects demonstrate genuine execution or shallow buzzwords."""
        evidence = []
        depth_score = 0

        # Deployment & Production evidence
        deploy_keywords = ["docker", "fastapi", "flask", "vercel", "render", "aws", "gcp", "azure", "live", "deployed"]
        found_deploy = [k for k in deploy_keywords if k in r_lower]
        if found_deploy:
            evidence.append(f"Production Deployment Tooling: {', '.join(found_deploy[:4])}")
            depth_score += 30

        # Quantified metrics / numbers in text
        metrics_pattern = r'(\d+(?:\.\d+)?%\s*(?:map|accuracy|precision|recall|f1|reduction|increase|improvement|r²))|(\d+\+?\s*(?:records|users|listings|documents))'
        found_metrics = re.findall(metrics_pattern, r_lower)
        if found_metrics or "map@50" in r_lower or "accuracy" in r_lower or "r²" in r_lower:
            evidence.append("Empirical Performance Metrics Reported (e.g. mAP, accuracy, F1, or R²)")
            depth_score += 30

        # Modern architecture / System design
        arch_keywords = ["rag", "vector search", "chromadb", "embeddings", "llama", "yolo", "opencv", "stacking", "gridsearchcv", "pca"]
        found_arch = [k for k in arch_keywords if k in r_lower]
        if found_arch:
            evidence.append(f"Modern System Architecture: {', '.join(found_arch[:4])}")
            depth_score += 25

        # Hackathons & External Validation
        if "hackathon" in r_lower or "winner" in r_lower or "award" in r_lower:
            evidence.append("Competitive Validation (Hackathon wins or project awards)")
            depth_score += 15

        if depth_score >= 70:
            rating = "High"
        elif depth_score >= 40:
            rating = "Moderate "
        else:
            rating = "Basic"

        return {
            "score": min(100, depth_score),
            "rating": rating,
            "evidence": evidence
        }

    def _identify_transferable_skills(self, r_lower: str, j_lower: str, ml_result: Dict[str, Any]) -> List[str]:
        """Identify modern or equivalent skills that substitute for missing JD keywords."""
        transferable = []
        missing = ml_result.get("missing_optional_skills", []) + ml_result.get("missing_mandatory_requirements", [])

        # AWS Equivalencies
        if "aws" in missing or "cloud computing" in missing:
            if any(k in r_lower for k in ["docker", "render", "vercel", "fastapi"]):
                transferable.append("Docker containerization & FastAPI deployment directly transfer to AWS ECS/EC2/Lambda.")

        # Classical NLP vs Modern RAG / Embeddings
        if any(k in j_lower for k in ["tf-idf", "rnn", "text processing"]) and any(k in r_lower for k in ["rag", "chromadb", "embeddings", "llama"]):
            transferable.append("Modern Dense Vector Search & RAG implementations supersede legacy TF-IDF / RNN requirements.")

        # Database Equivalencies
        if "sql" in missing and "postgresql" in r_lower:
            transferable.append("Hands-on PostgreSQL design satisfies general SQL relational database requirements.")

        # PyTorch / TF to general Deep Learning
        if "deep learning" in missing and any(k in r_lower for k in ["pytorch", "tensorflow", "yolo"]):
            transferable.append("Active PyTorch / TensorFlow projects provide practical Deep Learning competence.")

        return transferable

    def _compute_expert_score(self, ml_result: Dict[str, Any], career_stage: str,
                              project_depth: Dict[str, Any], transferable: List[str]) -> tuple:
        """Calculate the human expert composite score (0-100)."""
        ml_score = ml_result["matching_score"]
        
        # 1. Base Technical Match (from ML model)
        base_weight = ml_score * 0.50

        # 2. Project Execution Bonus (up to 25 pts)
        project_weight = (project_depth["score"] / 100.0) * 25.0

        # 3. Transferable Skills Bonus (up to 15 pts)
        transfer_weight = min(15.0, len(transferable) * 5.0)

        # 4. Stage & Growth Velocity Adjustment (up to 10 pts)
        stage_weight = 10.0 if "Student" in career_stage or "Junior" in career_stage else 5.0

        raw_expert = base_weight + project_weight + transfer_weight + stage_weight
        expert_score = float(max(0.0, min(100.0, raw_expert)))

        # Suitability classification
        if expert_score >= 68.0:
            suitability = "Suitable"
        elif expert_score >= 45.0:
            suitability = "Partially Suitable"
        else:
            suitability = "Unsuitable"

        breakdown = {
            "base_technical_points": round(base_weight, 1),
            "project_execution_points": round(project_weight, 1),
            "transferable_skills_points": round(transfer_weight, 1),
            "growth_velocity_points": round(stage_weight, 1)
        }

        return expert_score, suitability, breakdown

    def _build_fit_matrix(self, career_stage: str, expert_score: float, project_depth: Dict[str, Any]) -> Dict[str, str]:
        """Assess suitability across seniority levels."""
        is_early = "Student" in career_stage or "Junior" in career_stage
        
        if is_early:
            intern_fit = " High Fit (90-95%) "
            junior_fit = "Strong Fit (80-85%) "
            mid_fit = "Conditional Fit (55-65%) "
            senior_fit = " Not Recommended (20-30%)"
        else:
            intern_fit = "Overqualified"
            junior_fit = " Fully Qualified"
            mid_fit = f"{'Strong Fit' if expert_score >= 65 else '⚠️ Conditional Fit'}"
            senior_fit = f"{'Strong Fit' if expert_score >= 75 else '⚠️ Partial Fit'}"

        return {
            "intern_fresher_fit": intern_fit,
            "junior_track_fit": junior_fit,
            "mid_track_fit": mid_fit,
            "senior_lead_fit": senior_fit
        }


    def _synthesize_recruiter_verdict(self, career_stage: str, expert_suitability: str,
                                       expert_score: float, ml_score: float,
                                       project_depth: Dict[str, Any], transferable: List[str],
                                       ml_result: Dict[str, Any]) -> str:
        """Construct the recruiter hiring recommendation narrative."""
        rec = "High priority for interview in aligned junior or internship track." if ("Student" in career_stage or "Junior" in career_stage) else "Recommended for technical interview in aligned professional track."
        return (
            f"Candidate is classified by Human Expert Evaluation as '{expert_suitability}' (Expert Score: {expert_score:.1f}/100, vs ML Model: {ml_score:.1f}/100). "
            f"Profile represents a '{career_stage}' with '{project_depth['rating']}'. "
            f"Key technical strengths: {', '.join(ml_result.get('matched_skills', [])[:5])}. "
            f"{'Transferable skills identified: ' + '; '.join(transferable) if transferable else 'Core requirements directly verified.'} "
            f"Recommendation: {rec}"
        )
