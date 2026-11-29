"""
Comprehensive Skill Taxonomy, Synonym Resolution, and Requirement Extraction.
"""

import re
from typing import Set, Dict, List, Tuple, Any
from rapidfuzz import fuzz

# Core skill aliases and canonical representations
CANONICAL_SKILL_MAP = {
    # Programming Languages
    "python": ["python", "python3", "py"],
    "javascript": ["javascript", "js", "ecmascript"],
    "typescript": ["typescript", "ts"],
    "java": ["java", "core java", "j2ee"],
    "c++": ["c++", "cpp"],
    "c#": ["c#", "csharp", ".net"],
    "golang": ["golang", "go language"],
    "ruby": ["ruby", "ruby on rails"],
    "php": ["php", "laravel"],
    "sql": ["sql", "structured query language", "tsql", "plsql", "relational database", "relational databases"],
    "r": ["r language", "r programming"],
    "scala": ["scala"],
    "rust": ["rust"],
    "html/css": ["html", "html5", "css", "css3", "sass", "bootstrap", "tailwind"],

    # AI / ML / Data Science
    "machine learning": ["machine learning", "ml", "statistical learning", "predictive modeling", "predictive models"],
    "deep learning": ["deep learning", "dl", "neural networks", "ann", "cnn", "rnn", "lstm"],
    "nlp": ["natural language processing", "nlp", "llm", "large language models", "transformers", "bert", "gpt", "text mining", "sentiment analysis"],
    "computer vision": ["computer vision", "cv", "object detection", "image segmentation", "opencv", "yolo"],
    "pytorch": ["pytorch", "torch"],
    "tensorflow": ["tensorflow", "tf", "keras"],
    "scikit-learn": ["scikit-learn", "sklearn"],
    "pandas": ["pandas"],
    "numpy": ["numpy"],
    "data engineering": ["data engineering", "etl", "data pipeline", "airflow", "spark", "hadoop", "kafka"],
    "big data": ["big data", "hadoop", "spark", "pyspark", "databricks"],
    "mlops": ["mlops", "mlflow", "kubeflow", "model deployment", "model monitoring", "cloud-based model deployment", "deployed analytical applications", "deploying models"],
    "generative ai": ["generative ai", "genai", "prompt engineering", "langchain", "rag"],

    # Cloud & DevOps
    "cloud computing": ["cloud computing", "cloud platforms", "cloud technologies", "cloud"],
    "aws": ["aws", "amazon web services", "ec2", "s3", "lambda", "sagemaker", "amazon cloud"],
    "azure": ["azure", "microsoft azure", "azure devops"],
    "gcp": ["gcp", "google cloud", "google cloud platform", "bigquery"],
    "docker": ["docker", "containerization"],
    "kubernetes": ["kubernetes", "k8s"],
    "ci/cd": ["ci/cd", "continuous integration", "jenkins", "github actions", "gitlab ci"],
    "git": ["git", "github", "gitlab", "version control"],
    "linux": ["linux", "unix", "bash", "shell scripting"],

    # Databases
    "postgresql": ["postgresql", "postgres"],
    "mysql": ["mysql"],
    "mongodb": ["mongodb", "mongo", "nosql"],
    "redis": ["redis", "in-memory database"],
    "elasticsearch": ["elasticsearch", "elk stack"],

    # Web & Frameworks
    "react": ["react", "react.js", "reactjs"],
    "node.js": ["node", "node.js", "nodejs", "express", "express.js"],
    "angular": ["angular", "angularjs"],
    "django": ["django"],
    "fastapi": ["fastapi"],
    "flask": ["flask"],
    "rest api": ["rest api", "restful api", "apis", "graphql", "microservices"],

    # Business, Analytics & Management
    "agile": ["agile", "scrum", "kanban", "sprints"],
    "project management": ["project management", "pmp", "jira", "confluence", "trello"],
    "data visualization": ["data visualization", "tableau", "power bi", "powerbi", "matplotlib", "seaborn"],
    "excel": ["excel", "advanced excel", "vlookup", "pivot tables"],
    "communication": ["communication skills", "verbal communication", "written communication", "presentation skills"],
    "problem solving": ["problem solving", "analytical thinking", "critical thinking"],
    "management consulting": ["management consulting", "strategy consulting"],
    "market research": ["market research", "competitive analysis"],
    "financial modeling": ["financial modeling", "valuation", "dcg", "mergers & acquisitions", "m&a"],
    "market analysis": ["market analysis", "industry analysis", "trend analysis"],
    "business strategy": ["business strategy", "corporate strategy", "growth strategy"],
    "project management": ["project management", "pmp", "agile", "scrum", "kanban"],
    "stakeholder management": ["stakeholder management", "client relationship management", "cross-functional collaboration"],
    "strategic planning": ["strategic planning", "business planning", "corporate strategy"],
    "communication": ["communication", "written communication", "verbal communication", "presentation skills", "interpersonal skills"],
    "leadership": ["leadership", "team leadership", "team management", "people management", "mentorship", "coaching"],
    "teamwork": ["teamwork", "collaboration", "team player", "cross-functional collaboration"],
    "problem solving": ["problem solving", "analytical thinking", "critical thinking", "decision making"],
    "analytical skills": ["analytical skills", "analytical thinking", "data analysis", "quantitative analysis", "statistical analysis"],
    "creativity": ["creativity", "innovative thinking", "creative problem solving", "design thinking"],
    "digital marketing": ["digital marketing", "marketing", "content marketing", "campaign management", "lead generation"],
    "seo": ["seo", "search engine optimization"],
    "sem/ppc": ["sem", "ppc", "pay-per-click", "search engine marketing"],
    "smm": ["smm", "social media marketing"],
    "crm": ["crm", "customer relationship management", "hubspot", "salesforce"],
    "web analytics": ["google analytics", "ga4", "web analytics"]
}

# Invert alias dictionary for O(1) canonical lookup
ALIAS_TO_CANONICAL = {}
for canonical, aliases in CANONICAL_SKILL_MAP.items():
    for alias in aliases:
        ALIAS_TO_CANONICAL[alias.lower()] = canonical


class SkillExtractor:
    """Extracts, standardizes, and matches skills between resumes and JDs."""

    def __init__(self):
        self.canonical_map = CANONICAL_SKILL_MAP
        self.alias_map = ALIAS_TO_CANONICAL

    def extract_skills(self, text: str) -> Set[str]:
        """Extract canonical skills from text using phrase-boundary and regex matching."""
        if not text:
            return set()

        text_lower = " " + text.lower() + " "
        found_skills = set()

        # Check all known aliases with word boundaries
        for alias, canonical in self.alias_map.items():
            # Escape regex special characters (e.g. c++, c#)
            pattern = r'(?<![a-zA-Z0-9])' + re.escape(alias) + r'(?![a-zA-Z0-9])'
            if re.search(pattern, text_lower):
                found_skills.add(canonical)

        # Implicit parent skill inferences
        if any(s in found_skills for s in ["pandas", "numpy", "scikit-learn", "pytorch", "tensorflow", "fastapi", "flask", "django"]):
            found_skills.add("python")
        if any(s in found_skills for s in ["react", "node.js", "angular"]):
            found_skills.add("javascript")
        if any(s in found_skills for s in ["pytorch", "tensorflow", "keras", "yolo"]):
            found_skills.add("deep learning")

        return found_skills

    def match_skills(self, resume_text: str, jd_text: str) -> Dict[str, Any]:
        """
        Compare skills between Resume and Job Description.
        Returns:
            - matched_skills: Skills present in both.
            - missing_mandatory_skills: Core requirements present in JD requirements section but missing in resume.
            - missing_optional_skills: Nice-to-have or general JD skills missing in resume.
            - skill_coverage: Proportion of required skills satisfied.
        """
        r_skills = self.extract_skills(resume_text)
        j_skills = self.extract_skills(jd_text)

        matched = sorted(list(r_skills & j_skills))
        missing = sorted(list(j_skills - r_skills))

        # Identify preferred / optional skills mentioned with 'preferred', 'nice to have', 'plus'
        pref_pattern = r'([^\.\n;]+(?:is preferred|are preferred|preferred|nice to have|plus))'
        pref_matches = re.findall(pref_pattern, jd_text.lower())
        preferred_jd_skills = set()
        for pm in pref_matches:
            preferred_jd_skills.update(self.extract_skills(pm))

        # Check for mandatory sections in JD (e.g. 'Must have', 'Required', 'Mandatory')
        mandatory_pattern = r'(?:must\s+have|required\s+skills|mandatory|minimum\s+qualifications)([\s\S]*?)(?:nice\s+to\s+have|preferred|plus|responsibilities|$)'
        match = re.search(mandatory_pattern, jd_text.lower())
        
        mandatory_jd_skills = set()
        if match:
            mandatory_text = match.group(1)
            mandatory_jd_skills = self.extract_skills(mandatory_text)

        # Confirm missing mandatory skills (filter out any that are explicitly preferred)
        if mandatory_jd_skills:
            missing_mandatory = sorted(list(mandatory_jd_skills & set(missing)))
        else:
            missing_non_pref = [s for s in missing if s not in preferred_jd_skills]
            missing_mandatory = sorted(list(set(missing_non_pref[:3])))

        missing_optional = sorted(list(set(missing) - set(missing_mandatory)))

        total_jd_count = len(j_skills)
        coverage = (len(matched) / total_jd_count) if total_jd_count > 0 else 0.0

        return {
            "candidate_skills": sorted(list(r_skills)),
            "required_skills": sorted(list(j_skills)),
            "matched_skills": matched,
            "missing_mandatory_skills": missing_mandatory,
            "missing_optional_skills": missing_optional,
            "skill_coverage": round(coverage, 3),
            "matched_count": len(matched),
            "missing_count": len(missing)
        }
