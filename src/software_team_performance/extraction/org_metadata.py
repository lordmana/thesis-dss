"""Organization metadata mapping and repository metrics classification rules."""

from typing import Any, Dict, Tuple

EVENT_TYPE_WHITELIST: Tuple[str, ...] = (
    "PushEvent",
    "PullRequestEvent",
    "PullRequestReviewEvent",
    "PullRequestReviewCommentEvent",
    "IssuesEvent",
    "IssueCommentEvent",
    "CommitCommentEvent",
    "CreateEvent",
    "DeleteEvent",
    "ReleaseEvent",
    "MemberEvent",
)

DEFAULT_ORG_METADATA: Dict[str, str] = {
    "enterprise": "Independent / Other",
    "continent": "Unknown",
    "country": "Unknown",
    "org_category": "Other",
}

ORG_METADATA_MAP: Dict[str, Dict[str, str]] = {
    # Alphabet / Google (5)
    "google": {"enterprise": "Alphabet / Google", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "googleapis": {"enterprise": "Alphabet / Google", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "GoogleCloudPlatform": {"enterprise": "Alphabet / Google", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "googleinterns": {"enterprise": "Alphabet / Google", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "terraform-google-modules": {"enterprise": "Alphabet / Google", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},

    # Microsoft / GitHub (5)
    "microsoft": {"enterprise": "Microsoft", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "Azure": {"enterprise": "Microsoft", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "MicrosoftDocs": {"enterprise": "Microsoft", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "dotnet": {"enterprise": "Microsoft", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "npm": {"enterprise": "Microsoft", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},

    # Amazon (2)
    "aws": {"enterprise": "Amazon", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "awslabs": {"enterprise": "Amazon", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},

    # IBM / Red Hat (7)
    "IBM": {"enterprise": "IBM", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "OpenLiberty": {"enterprise": "IBM", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "ansible-collections": {"enterprise": "IBM / Red Hat", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "openshift": {"enterprise": "IBM / Red Hat", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "theforeman": {"enterprise": "IBM / Red Hat", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "ManageIQ": {"enterprise": "IBM / Red Hat", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "RedHatInsights": {"enterprise": "IBM / Red Hat", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},

    # Meta (1)
    "facebook": {"enterprise": "Meta Platforms", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},

    # SUSE (2)
    "openSUSE": {"enterprise": "SUSE", "continent": "Europe", "country": "Germany", "org_category": "Open Source / Foundation"},
    "rancher": {"enterprise": "SUSE", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},

    # SAP (2)
    "SAP": {"enterprise": "SAP", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},
    "gardener": {"enterprise": "SAP", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},

    # WSO2 (2)
    "wso2": {"enterprise": "WSO2", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "ballerina-platform": {"enterprise": "WSO2", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},

    # Cloud Foundry / Paketo (2)
    "cloudfoundry": {"enterprise": "Cloud Foundry Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "paketo-buildpacks": {"enterprise": "Cloud Foundry Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},

    # UK Government & Public Bodies (10)
    "alphagov": {"enterprise": "UK Government (GDS)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "DEFRA": {"enterprise": "UK Government (Defra)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "hmcts": {"enterprise": "UK Government (HMCTS)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "hmrc": {"enterprise": "UK Government (HMRC)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "ministryofjustice": {"enterprise": "UK Government (MoJ)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "ONSdigital": {"enterprise": "UK Government (ONS)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "SkillsFundingAgency": {"enterprise": "UK Government (DfE)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "UKHomeOffice": {"enterprise": "UK Government (Home Office)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "companieshouse": {"enterprise": "UK Government (Companies House)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},
    "wmfs": {"enterprise": "UK Public Sector (WMFS)", "continent": "Europe", "country": "United Kingdom", "org_category": "Government"},

    # Other Governments & Public Sector (5)
    "cisagov": {"enterprise": "US Government (CISA)", "continent": "North America", "country": "United States", "org_category": "Government"},
    "bcgov": {"enterprise": "Government of British Columbia", "continent": "North America", "country": "Canada", "org_category": "Government"},
    "City-of-Helsinki": {"enterprise": "City of Helsinki", "continent": "Europe", "country": "Finland", "org_category": "Government"},
    "navikt": {"enterprise": "Norwegian Labour & Welfare (NAV)", "continent": "Europe", "country": "Norway", "org_category": "Government"},
    "Opetushallitus": {"enterprise": "Finnish National Agency for Education", "continent": "Europe", "country": "Finland", "org_category": "Government"},

    # Major Foundations & Open Source Communities (10)
    "apache": {"enterprise": "Apache Software Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "conda-forge": {"enterprise": "NumFOCUS (conda-forge)", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "flathub": {"enterprise": "Flathub / GNOME Foundation", "continent": "Europe", "country": "International", "org_category": "Open Source / Foundation"},
    "jenkinsci": {"enterprise": "Continuous Delivery Foundation (CDF)", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "kubernetes-sigs": {"enterprise": "Cloud Native Computing Foundation (CNCF)", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "mozilla": {"enterprise": "Mozilla Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "rust-lang": {"enterprise": "Rust Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "w3c": {"enterprise": "World Wide Web Consortium (W3C)", "continent": "North America", "country": "United States", "org_category": "Standards / Non-Profit"},
    "xbmc": {"enterprise": "Kodi / XBMC Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "OCA": {"enterprise": "Odoo Community Association (OCA)", "continent": "Europe", "country": "Belgium", "org_category": "Open Source / Foundation"},

    # Education & Academic (7)
    "ccnmtl": {"enterprise": "Columbia University (CTL)", "continent": "North America", "country": "United States", "org_category": "Education"},
    "learn-co-students": {"enterprise": "Flatiron School", "continent": "North America", "country": "United States", "org_category": "Education"},
    "lsst": {"enterprise": "Vera C. Rubin Observatory / AURA", "continent": "North America", "country": "United States", "org_category": "Education"},
    "sul-dlss": {"enterprise": "Stanford University Libraries", "continent": "North America", "country": "United States", "org_category": "Education"},
    "hcsp": {"enterprise": "Hungry Courage School", "continent": "Asia", "country": "China", "org_category": "Education"},
    "mate-academy": {"enterprise": "Mate Academy", "continent": "Europe", "country": "Ukraine", "org_category": "Education"},
    "progedu": {"enterprise": "National Taiwan University (ProgEdu)", "continent": "Asia", "country": "Taiwan", "org_category": "Education"},

    # Enterprise Tech Vendors & Scale-ups (15)
    "adobe": {"enterprise": "Adobe", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "Automattic": {"enterprise": "Automattic", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "DataDog": {"enterprise": "Datadog", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "elastic": {"enterprise": "Elastic", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "hashicorp": {"enterprise": "HashiCorp", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "mongodb": {"enterprise": "MongoDB", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "mulesoft": {"enterprise": "Salesforce / MuleSoft", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "newrelic": {"enterprise": "New Relic", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "palantir": {"enterprise": "Palantir Technologies", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "Shopify": {"enterprise": "Shopify", "continent": "North America", "country": "Canada", "org_category": "Tech Enterprise"},
    "pulumi": {"enterprise": "Pulumi", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "puppetlabs": {"enterprise": "Perforce / Puppet", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "dhis2": {"enterprise": "University of Oslo / DHIS2", "continent": "Europe", "country": "Norway", "org_category": "Education"},
    "equinor": {"enterprise": "Equinor", "continent": "Europe", "country": "Norway", "org_category": "Tech Enterprise"},
    "guardian": {"enterprise": "Guardian News & Media", "continent": "Europe", "country": "United Kingdom", "org_category": "Tech Enterprise"},

    # Ecosystem & Specialized Open Source / Tech (24)
    "adaptris": {"enterprise": "Adaptris", "continent": "Europe", "country": "United Kingdom", "org_category": "Tech Enterprise"},
    "bevry": {"enterprise": "Bevry", "continent": "Oceania", "country": "Australia", "org_category": "Tech Enterprise"},
    "brain-tec": {"enterprise": "brain-tec AG", "continent": "Europe", "country": "Switzerland", "org_category": "Tech Enterprise"},
    "cloudposse": {"enterprise": "Cloud Posse", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "diablomedia": {"enterprise": "Diablo Media", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "discourse": {"enterprise": "Discourse", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "ecomplus-stores": {"enterprise": "E-Com Plus", "continent": "South America", "country": "Brazil", "org_category": "Tech Enterprise"},
    "elementary": {"enterprise": "elementary LLC", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "exercism": {"enterprise": "Exercism", "continent": "Europe", "country": "United Kingdom", "org_category": "Tech Enterprise"},
    "fastify": {"enterprise": "OpenJS Foundation / Fastify", "continent": "Europe", "country": "International", "org_category": "Open Source / Foundation"},
    "folio-org": {"enterprise": "Open Library Foundation (FOLIO)", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "form8ion": {"enterprise": "form8ion", "continent": "Europe", "country": "United Kingdom", "org_category": "Open Source / Foundation"},
    "gardener": {"enterprise": "SAP (Gardener)", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},
    "giantswarm": {"enterprise": "Giant Swarm", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},
    "ioBroker": {"enterprise": "ioBroker GmbH", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},
    "konnectors": {"enterprise": "Cozy Cloud", "continent": "Europe", "country": "France", "org_category": "Tech Enterprise"},
    "micronaut-projects": {"enterprise": "Micronaut Foundation", "continent": "North America", "country": "United States", "org_category": "Open Source / Foundation"},
    "nextcloud": {"enterprise": "Nextcloud GmbH", "continent": "Europe", "country": "Germany", "org_category": "Tech Enterprise"},
    "oat-sa": {"enterprise": "Open Assessment Technologies", "continent": "Europe", "country": "Luxembourg", "org_category": "Tech Enterprise"},
    "Particular": {"enterprise": "Particular Software", "continent": "Europe", "country": "United Kingdom", "org_category": "Tech Enterprise"},
    "plus3it": {"enterprise": "Plus3 IT Systems", "continent": "North America", "country": "United States", "org_category": "Tech Enterprise"},
    "silverstripe": {"enterprise": "SilverStripe", "continent": "Oceania", "country": "New Zealand", "org_category": "Tech Enterprise"},
    "vaadin": {"enterprise": "Vaadin", "continent": "Europe", "country": "Finland", "org_category": "Tech Enterprise"},
    "voxpupuli": {"enterprise": "Vox Pupuli", "continent": "Europe", "country": "International", "org_category": "Open Source / Foundation"},
    "YunoHost-Apps": {"enterprise": "YunoHost", "continent": "Europe", "country": "France", "org_category": "Open Source / Foundation"},
    "yiisoft": {"enterprise": "Yii Software", "continent": "Europe", "country": "International", "org_category": "Open Source / Foundation"},

    # East Asia - China (4)
    "alibaba": {"enterprise": "Alibaba Group", "continent": "Asia", "country": "China", "org_category": "Tech Enterprise"},
    "pingcap": {"enterprise": "PingCAP", "continent": "Asia", "country": "China", "org_category": "Tech Enterprise"},
    "ant-design": {"enterprise": "Ant Group", "continent": "Asia", "country": "China", "org_category": "Tech Enterprise"},
    "Tencent": {"enterprise": "Tencent Holdings", "continent": "Asia", "country": "China", "org_category": "Tech Enterprise"},

    # East Asia - Japan & South Korea (2)
    "line": {"enterprise": "LY Corporation", "continent": "Asia", "country": "Japan", "org_category": "Tech Enterprise"},
    "naver": {"enterprise": "Naver Corporation", "continent": "Asia", "country": "South Korea", "org_category": "Tech Enterprise"},

    # South Asia - India & Regional (4)
    "hasura": {"enterprise": "Hasura", "continent": "Asia", "country": "India", "org_category": "Tech Enterprise"},
    "postmanlabs": {"enterprise": "Postman", "continent": "Asia", "country": "India", "org_category": "Tech Enterprise"},
    "razorpay": {"enterprise": "Razorpay", "continent": "Asia", "country": "India", "org_category": "Tech Enterprise"},
    "fossasia": {"enterprise": "FOSSASIA", "continent": "Asia", "country": "International (Asia)", "org_category": "Open Source / Foundation"},

    # Southeast Asia - Singapore & Indonesia (3)
    "GovTechSG": {"enterprise": "Government Technology Agency of Singapore", "continent": "Asia", "country": "Singapore", "org_category": "Government"},
    "gojek": {"enterprise": "GoTo Group", "continent": "Asia", "country": "Indonesia", "org_category": "Tech Enterprise"},
    "grab": {"enterprise": "Grab", "continent": "Asia", "country": "Singapore", "org_category": "Tech Enterprise"},

    # Africa - Pan-African, South Africa, Kenya, Tunisia (4)
    "kobotoolbox": {"enterprise": "KoboToolbox", "continent": "Africa", "country": "International / Africa", "org_category": "Open Source / Foundation"},
    "OpenUpSA": {"enterprise": "OpenUp South Africa", "continent": "Africa", "country": "South Africa", "org_category": "Non-Profit / Civic Tech"},
    "ushahidi": {"enterprise": "Ushahidi", "continent": "Africa", "country": "Kenya", "org_category": "Non-Profit / Civic Tech"},
    "instadeepai": {"enterprise": "InstaDeep (BioNTech)", "continent": "Africa", "country": "Tunisia", "org_category": "Tech Enterprise"},

    # Latin America - Brazil & Argentina (2)
    "vtex": {"enterprise": "VTEX", "continent": "South America", "country": "Brazil", "org_category": "Tech Enterprise"},
    "mercadolibre": {"enterprise": "Mercado Libre", "continent": "South America", "country": "Argentina", "org_category": "Tech Enterprise"},
}


def get_org_metadata(org_name: str) -> Dict[str, str]:
    """Retrieve metadata for a given GitHub organization with fallback."""
    return ORG_METADATA_MAP.get(org_name, DEFAULT_ORG_METADATA)


def classify_repository_metrics(
    contributors_total: int,
    contributors_human: int,
    active_years: int,
    active_months: int,
    total_events: int,
    stars: int,
    target_start_year: int = 2020,
    target_end_year: int = 2025,
) -> Dict[str, str]:
    """Deterministically classify repository metrics into categorical tiers.

    Args:
        contributors_total: Total unique actors observed.
        contributors_human: Non-bot unique actors.
        active_years: Count of distinct years with activity.
        active_months: Count of distinct months with activity.
        total_events: Total event row count in target window.
        stars: Star count recorded in repository manifest.
        target_start_year: Baseline comparison window start.
        target_end_year: Baseline comparison window end.

    Returns:
        Dictionary of tier labels for multi-dimensional classification.
    """
    # 1. Contributor Tier
    if contributors_human >= 250:
        contributor_tier = "Very Large (250+)"
    elif contributors_human >= 50:
        contributor_tier = "Large (50-249)"
    elif contributors_human >= 10:
        contributor_tier = "Medium (10-49)"
    else:
        contributor_tier = "Small (<10)"

    # 2. Time Coverage Tier (target is 6 calendar years: 2020-2025)
    total_target_years = max(1, target_end_year - target_start_year + 1)
    if active_years >= total_target_years:
        time_coverage = f"Full Span ({target_start_year}-{target_end_year})"
    elif active_years >= 4:
        time_coverage = f"Broad Coverage ({active_years} yrs)"
    elif active_years >= 2:
        time_coverage = f"Partial Coverage ({active_years} yrs)"
    else:
        time_coverage = f"Narrow Coverage ({active_years} yr)"

    # 3. Activity Continuity Tier (total target months ~ 60)
    if active_months >= 48:
        continuity_tier = "High Continuity (48+ mos)"
    elif active_months >= 24:
        continuity_tier = "Moderate Continuity (24-47 mos)"
    else:
        continuity_tier = "Low Continuity (<24 mos)"

    # 4. Event Scale Tier
    if total_events >= 50000:
        event_scale_tier = "50K+"
    elif total_events >= 10000:
        event_scale_tier = "10K-50K"
    elif total_events >= 1000:
        event_scale_tier = "1K-10K"
    else:
        event_scale_tier = "< 1K"

    # 5. Stars Tier
    if stars >= 10000:
        stars_tier = "10K+"
    elif stars >= 1000:
        stars_tier = "1K-10K"
    elif stars >= 100:
        stars_tier = "100-1K"
    else:
        stars_tier = "< 100"

    return {
        "contributor_tier": contributor_tier,
        "time_coverage": time_coverage,
        "continuity_tier": continuity_tier,
        "event_scale_tier": event_scale_tier,
        "stars_tier": stars_tier,
    }
