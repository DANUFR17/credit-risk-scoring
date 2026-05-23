"""
tests/test_schemas.py — Unit tests untuk Pydantic schemas.

Cara run:
    pytest tests/ -v
    pytest tests/ -v --tb=short   # output lebih ringkas
"""

import pytest
from pydantic import ValidationError

import sys
sys.path.insert(0, "..")

from api.schemas import (
    ApplicantFeatures,
    BulkPredictRequest,
    RiskLabel,
)
from api.model import get_risk_label


# ── Fixture: valid applicant data ──
@pytest.fixture
def valid_applicant_data():
    return {
        "revolving_utilization": 0.42,
        "age": 45,
        "late_30_59_days": 0,
        "debt_ratio": 0.35,
        "monthly_income": 5000.0,
        "open_credit_lines": 8,
        "late_90_days": 0,
        "real_estate_loans": 1,
        "late_60_89_days": 0,
        "dependents": 2,
    }


# ──────────────────────────────────────────────
# ApplicantFeatures validation tests
# ──────────────────────────────────────────────

class TestApplicantFeaturesValidation:

    def test_valid_input_passes(self, valid_applicant_data):
        """Valid input tidak boleh raise error."""
        applicant = ApplicantFeatures(**valid_applicant_data)
        assert applicant.age == 45
        assert applicant.revolving_utilization == 0.42

    def test_optional_fields_can_be_none(self, valid_applicant_data):
        """monthly_income dan dependents boleh None."""
        valid_applicant_data["monthly_income"] = None
        valid_applicant_data["dependents"]     = None
        applicant = ApplicantFeatures(**valid_applicant_data)
        assert applicant.monthly_income is None
        assert applicant.dependents     is None

    def test_age_below_minimum_rejected(self, valid_applicant_data):
        """age < 18 harus ditolak."""
        valid_applicant_data["age"] = 17
        with pytest.raises(ValidationError) as exc_info:
            ApplicantFeatures(**valid_applicant_data)
        assert "age" in str(exc_info.value)

    def test_age_zero_rejected(self, valid_applicant_data):
        """age = 0 tidak valid secara bisnis."""
        valid_applicant_data["age"] = 0
        with pytest.raises(ValidationError):
            ApplicantFeatures(**valid_applicant_data)

    def test_negative_revolving_utilization_rejected(self, valid_applicant_data):
        """Utilization negatif tidak mungkin."""
        valid_applicant_data["revolving_utilization"] = -0.1
        with pytest.raises(ValidationError):
            ApplicantFeatures(**valid_applicant_data)

    def test_extremely_high_utilization_rejected(self, valid_applicant_data):
        """Utilization > 1.5 dianggap error input."""
        valid_applicant_data["revolving_utilization"] = 2.0
        with pytest.raises(ValidationError) as exc_info:
            ApplicantFeatures(**valid_applicant_data)
        assert "unusually high" in str(exc_info.value)

    def test_extreme_debt_ratio_rejected(self, valid_applicant_data):
        """Debt ratio > 10 dianggap error (user mungkin input persentase bukan rasio)."""
        valid_applicant_data["debt_ratio"] = 150.0
        with pytest.raises(ValidationError) as exc_info:
            ApplicantFeatures(**valid_applicant_data)
        assert "debt_ratio" in str(exc_info.value)

    def test_negative_late_payments_rejected(self, valid_applicant_data):
        """Jumlah keterlambatan tidak bisa negatif."""
        valid_applicant_data["late_30_59_days"] = -1
        with pytest.raises(ValidationError):
            ApplicantFeatures(**valid_applicant_data)

    def test_late_90_consistency_check(self, valid_applicant_data):
        """
        late_90 tidak boleh jauh melebihi total late lainnya.
        Business rule: 90-day late implies earlier late payments.
        """
        valid_applicant_data["late_30_59_days"] = 0
        valid_applicant_data["late_60_89_days"] = 0
        valid_applicant_data["late_90_days"]    = 10  # inconsistent
        with pytest.raises(ValidationError) as exc_info:
            ApplicantFeatures(**valid_applicant_data)
        assert "inconsistently" in str(exc_info.value)

    def test_zero_income_is_valid(self, valid_applicant_data):
        """Income 0 valid (unemployed applicant)."""
        valid_applicant_data["monthly_income"] = 0.0
        applicant = ApplicantFeatures(**valid_applicant_data)
        assert applicant.monthly_income == 0.0

    def test_string_numbers_coerced(self, valid_applicant_data):
        """Pydantic otomatis coerce string ke float/int jika valid."""
        valid_applicant_data["revolving_utilization"] = "0.42"
        valid_applicant_data["age"]                   = "45"
        applicant = ApplicantFeatures(**valid_applicant_data)
        assert applicant.revolving_utilization == 0.42
        assert applicant.age == 45


# ──────────────────────────────────────────────
# BulkPredictRequest tests
# ──────────────────────────────────────────────

class TestBulkPredictRequest:

    def test_empty_list_rejected(self, valid_applicant_data):
        """Bulk request dengan list kosong harus ditolak."""
        with pytest.raises(ValidationError) as exc_info:
            BulkPredictRequest(applicants=[])
        assert "min_length" in str(exc_info.value).lower() or "at least" in str(exc_info.value).lower()

    def test_single_applicant_valid(self, valid_applicant_data):
        """Satu aplikant valid."""
        req = BulkPredictRequest(applicants=[valid_applicant_data])
        assert len(req.applicants) == 1

    def test_max_1000_applicants(self, valid_applicant_data):
        """Lebih dari 1000 aplikant harus ditolak."""
        with pytest.raises(ValidationError):
            BulkPredictRequest(applicants=[valid_applicant_data] * 1001)


# ──────────────────────────────────────────────
# Risk label tests
# ──────────────────────────────────────────────

class TestGetRiskLabel:

    def test_low_risk(self):
        assert get_risk_label(0.05) == RiskLabel.LOW
        assert get_risk_label(0.19) == RiskLabel.LOW

    def test_medium_risk(self):
        assert get_risk_label(0.20) == RiskLabel.MEDIUM
        assert get_risk_label(0.49) == RiskLabel.MEDIUM

    def test_high_risk(self):
        assert get_risk_label(0.50) == RiskLabel.HIGH
        assert get_risk_label(0.95) == RiskLabel.HIGH

    def test_boundary_values(self):
        assert get_risk_label(0.0)  == RiskLabel.LOW
        assert get_risk_label(1.0)  == RiskLabel.HIGH
        assert get_risk_label(0.20) == RiskLabel.MEDIUM
        assert get_risk_label(0.50) == RiskLabel.HIGH
