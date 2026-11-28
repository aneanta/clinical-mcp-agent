import json
import re
from datetime import date, datetime, time, timedelta, timezone
from pathlib import Path


FHIR_DIR = (
    Path(__file__).resolve().parents[2]
    / "synthea"
    / "output"
    / "fhir"
)
FIXTURE_FHIR_DIR = (
    Path(__file__).resolve().parent
    / "fixtures"
    / "fhir"
)

LOINC_SYSTEM = "http://loinc.org"
SUPPORTED_OBSERVATION_STATUSES = {
    "final",
    "amended",
    "corrected",
}

TEST_REFERENCE_RANGES = {
    "Glucose [Mass/volume] in Blood": "70 - 99 mg/dL",
    "Creatinine [Mass/volume] in Blood": "0.6 - 1.3 mg/dL",
    "Sodium [Moles/volume] in Blood": "135 - 145 mmol/L",
    "Potassium [Moles/volume] in Blood": "3.5 - 5.0 mmol/L",
    "Calcium [Mass/volume] in Blood": "8.5 - 10.5 mg/dL",
}


class FHIRRepositoryError(Exception):
    """Error de lectura o ambigüedad en la fuente FHIR consultada."""


class AmbiguousPatientError(FHIRRepositoryError):
    """El mismo Patient.id aparece más de una vez en la fuente seleccionada."""


class BundleReadError(FHIRRepositoryError):
    """No se pudo leer o interpretar un Bundle de la fuente seleccionada."""


class FHIRSourceUnavailableError(FHIRRepositoryError):
    """La carpeta de la fuente de datos seleccionada no está disponible."""


# ============================================================
# HELPERS
# ============================================================

def _get_display(codeable_concept):
    if not isinstance(codeable_concept, dict):
        return None

    if codeable_concept.get("text"):
        return codeable_concept["text"]

    codings = codeable_concept.get("coding", [])
    if not isinstance(codings, list):
        return None

    for coding in codings:
        if not isinstance(coding, dict):
            continue
        if coding.get("display"):
            return coding["display"]

    return None


def _calculate_age(birth_date):
    if not birth_date:
        return None

    birth = date.fromisoformat(birth_date)
    today = date.today()

    return (
        today.year
        - birth.year
        - (
            (today.month, today.day)
            < (birth.month, birth.day)
        )
    )


def _get_patient_name(patient):
    names = patient.get("name", [])

    if not names:
        return None

    # Preferimos el nombre oficial si existe
    name = next(
        (
            item
            for item in names
            if item.get("use") == "official"
        ),
        names[0]
    )

    given = " ".join(name.get("given", []))
    family = name.get("family", "")

    return f"{given} {family}".strip()


def _get_observation_date(observation):
    return (
        observation.get("effectiveDateTime")
        or observation.get("issued")
        or observation.get(
            "effectivePeriod",
            {}
        ).get("start")
        or ""
    )


def _is_laboratory_observation(observation):
    categories = observation.get("category", [])
    if not isinstance(categories, list):
        return False

    for category in categories:
        if not isinstance(category, dict):
            continue
        codings = category.get("coding", [])
        if not isinstance(codings, list):
            continue
        for coding in codings:
            if (
                isinstance(coding, dict)
                and coding.get("code") == "laboratory"
            ):
                return True

    return False


def _extract_reference_range(observation):
    ranges = observation.get("referenceRange", [])

    if not ranges:
        return None

    reference = ranges[0]

    low = reference.get("low", {})
    high = reference.get("high", {})

    low_value = low.get("value")
    high_value = high.get("value")

    unit = (
        low.get("unit")
        or high.get("unit")
    )

    if (
        low_value is not None
        and high_value is not None
    ):
        if unit:
            return (
                f"{low_value} - "
                f"{high_value} {unit}"
            )

        return f"{low_value} - {high_value}"

    if reference.get("text"):
        return reference["text"]

    return None


# ============================================================
# CARGA DEL BUNDLE
# ============================================================

def _load_patient_bundle(patient_id):
    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError("patient_id debe ser una cadena no vacía.")

    is_fixture_patient = patient_id.startswith("synthetic-")
    source_dir = (
        FIXTURE_FHIR_DIR
        if is_fixture_patient
        else FHIR_DIR
    )
    if not source_dir.exists():
        raise FHIRSourceUnavailableError(
            "La fuente de datos FHIR seleccionada no está disponible."
        )
    if not source_dir.is_dir():
        raise FHIRSourceUnavailableError(
            "La ruta de la fuente de datos FHIR seleccionada no es un directorio."
        )

    matches = []
    try:
        file_paths = sorted(source_dir.glob("*.json"))
    except OSError as error:
        raise BundleReadError(
            "No se pudo enumerar la fuente de datos FHIR."
        ) from error

    for file_path in file_paths:
        if (
            not is_fixture_patient
            and (
                file_path.name.startswith("hospitalInformation")
                or file_path.name.startswith("practitionerInformation")
            )
        ):
            continue

        try:
            with open(file_path, "r", encoding="utf-8") as file:
                bundle = json.load(file)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as error:
            raise BundleReadError(
                f"No se pudo leer el Bundle {file_path.name}: {error}"
            ) from error

        if (
            not isinstance(bundle, dict)
            or bundle.get("resourceType") != "Bundle"
            or not isinstance(bundle.get("entry"), list)
        ):
            raise BundleReadError(
                f"El archivo {file_path.name} no contiene un Bundle válido."
            )

        for entry in bundle["entry"]:
            if not isinstance(entry, dict):
                continue
            resource = entry.get("resource")
            if (
                isinstance(resource, dict)
                and resource.get("resourceType") == "Patient"
                and resource.get("id") == patient_id
            ):
                matches.append((bundle, file_path))

    if len(matches) > 1:
        raise AmbiguousPatientError(
            f"Patient.id {patient_id!r} aparece más de una vez "
            "en la fuente seleccionada."
        )
    if not matches:
        return None
    return matches[0][0]


def _get_resources(bundle):
    resources = []
    for entry in bundle.get("entry", []):
        if not isinstance(entry, dict):
            continue
        resource = entry.get("resource")
        if isinstance(resource, dict):
            resources.append(resource)
    return resources


def _build_reference_index(bundle):
    index = {}

    for entry in bundle.get("entry", []):
        if not isinstance(entry, dict):
            continue

        resource = entry.get("resource")
        if not isinstance(resource, dict):
            continue

        full_url = entry.get("fullUrl")
        if isinstance(full_url, str) and full_url:
            _add_reference_index_entry(index, full_url, resource)

        resource_id = resource.get("id")
        if isinstance(resource_id, str) and resource_id:
            resource_type = resource.get("resourceType")
            if resource_type:
                _add_reference_index_entry(
                    index,
                    f"{resource_type}/{resource_id}",
                    resource,
                )
            _add_reference_index_entry(index, resource_id, resource)
            _add_reference_index_entry(
                index,
                f"urn:uuid:{resource_id}",
                resource,
            )

    return index


def _add_reference_index_entry(index, reference, resource):
    if reference not in index:
        index[reference] = resource
    elif index[reference] is not resource:
        index[reference] = None


def _resolve_reference(reference, reference_index):
    if not isinstance(reference, str):
        return None, "unresolved"
    if reference not in reference_index:
        return None, "unresolved"
    resource = reference_index[reference]
    if resource is None:
        return None, "ambiguous"
    return resource, None


def _resource_belongs_to_patient(resource, patient_id, reference_index):
    subject = resource.get("subject")
    reference = (
        subject.get("reference")
        if isinstance(subject, dict)
        else None
    )
    patient, error = _resolve_reference(reference, reference_index)
    return (
        error is None
        and patient.get("resourceType") == "Patient"
        and patient.get("id") == patient_id
    )


def _get_patient_resource(bundle, patient_id):
    return next(
        (
            resource
            for resource in _get_resources(bundle)
            if (
                resource.get("resourceType") == "Patient"
                and resource.get("id") == patient_id
            )
        ),
        None,
    )


# ============================================================
# PATIENT
# ============================================================

def get_patient(patient_id):
    try:
        bundle = _load_patient_bundle(patient_id)
    except FHIRRepositoryError as error:
        return {"error": str(error)}

    if not bundle:
        return {
            "error": "Paciente no encontrado."
        }

    patient = _get_patient_resource(bundle, patient_id)

    if not patient:
        return {
            "error": (
                "El Bundle no contiene "
                "un recurso Patient."
            )
        }

    birth_date = patient.get(
        "birthDate"
    )

    return {
        "name": _get_patient_name(patient),
        "age": _calculate_age(birth_date),
        "birth_date": birth_date
    }


# ============================================================
# MEDICATIONS
# ============================================================

def get_medications(patient_id):
    try:
        bundle = _load_patient_bundle(patient_id)
    except FHIRRepositoryError as error:
        return {"error": str(error)}

    if not bundle:
        return {
            "error": "Paciente no encontrado."
        }

    resources = _get_resources(bundle)
    reference_index = (
        _build_reference_index(bundle)
    )

    medication_requests = [
        resource
        for resource in resources
        if (
            resource.get("resourceType")
            == "MedicationRequest"
            and resource.get("status")
            == "active"
            and _resource_belongs_to_patient(
                resource,
                patient_id,
                reference_index,
            )
        )
    ]

    medications = []

    for request in medication_requests:

        name = _get_display(
            request.get(
                "medicationCodeableConcept"
            )
        )

        # Si FHIR utiliza medicationReference
        if not name:

            reference = (
                request
                .get(
                    "medicationReference",
                    {}
                )
                .get("reference")
            )

            if reference:

                medication_resource = (
                    reference_index.get(
                        reference
                    )
                )

                if medication_resource:
                    name = _get_display(
                        medication_resource.get(
                            "code"
                        )
                    )

        if name:
            medications.append(name)

    # Quitamos duplicados conservando orden
    medications = list(
        dict.fromkeys(medications)
    )

    return {
        "medications": medications
    }


# ============================================================
# LAB RESULTS
# ============================================================

def get_lab_results(patient_id):
    try:
        bundle = _load_patient_bundle(patient_id)
    except FHIRRepositoryError as error:
        return {"error": str(error)}

    if not bundle:
        return {
            "error": "Paciente no encontrado."
        }

    resources = _get_resources(bundle)
    reference_index = _build_reference_index(bundle)

    observations = [
        resource
        for resource in resources
        if (
            resource.get("resourceType")
            == "Observation"
            and _is_laboratory_observation(
                resource
            )
            and resource.get("status")
            in {
                "final",
                "amended",
                "corrected"
            }
            and _resource_belongs_to_patient(
                resource,
                patient_id,
                reference_index,
            )
        )
    ]

    # De momento trabajamos solo con
    # resultados numéricos.
    observations = [
        observation
        for observation in observations
        if isinstance(
            observation.get(
                "valueQuantity"
            ),
            dict
        )
    ]

    if not observations:
        return {
            "lab_results": {}
        }

    # Queremos el conjunto de resultados
    # correspondiente a la fecha más reciente.
    latest_date = max(
        _get_observation_date(
            observation
        )
        for observation
        in observations
    )

    latest_observations = [
        observation
        for observation in observations
        if _get_observation_date(
            observation
        ) == latest_date
    ]

    lab_results = {}

    for observation in latest_observations:

        name = _get_display(
            observation.get("code")
        )

        if not name:
            continue

        quantity = observation.get(
            "valueQuantity",
            {}
        )

        value = quantity.get("value")
        unit = quantity.get("unit")

        reference_range = _extract_reference_range(
            observation
        )

        if reference_range is not None:
            reference_range_source = "fhir"
        else:
            reference_range = TEST_REFERENCE_RANGES.get(
                name
            )

            if reference_range is not None:
                reference_range_source = "synthetic_test"
            else:
                reference_range_source = None

        lab_results[name] = {
            "value": value,
            "unit": unit,
            "reference_range": reference_range,
            "reference_range_source": reference_range_source,
            "date": (
                _get_observation_date(
                    observation
                )
            )
        }

    return {
        "lab_results": lab_results
    }


# ============================================================
# HISTORICAL LAB RESULTS
# ============================================================

_FHIR_PARTIAL_YEAR = re.compile(r"^\d{4}$")
_FHIR_PARTIAL_MONTH = re.compile(r"^\d{4}-\d{2}$")
_FHIR_DATE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
_FHIR_DATETIME = re.compile(
    r"^(\d{4}-\d{2}-\d{2})T"
    r"(\d{2}):(\d{2}):(\d{2})"
    r"(?:\.(\d+))?"
    r"(Z|[+-]\d{2}:\d{2})$"
)


def _parse_fhir_temporal_interval(value, require_instant=False):
    """Devuelve el intervalo UTC representado por la precisión FHIR recibida."""

    if not isinstance(value, str):
        return None
    if require_instant and "T" not in value:
        return None

    if _FHIR_PARTIAL_YEAR.fullmatch(value):
        if require_instant:
            return None
        year = int(value)
        if year >= 9999:
            return None
        try:
            start = datetime(year, 1, 1, tzinfo=timezone.utc)
            end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        except (ValueError, OverflowError):
            return None
        return start, end

    if _FHIR_PARTIAL_MONTH.fullmatch(value):
        if require_instant:
            return None
        try:
            year, month = (int(part) for part in value.split("-"))
            start = datetime(year, month, 1, tzinfo=timezone.utc)
        except ValueError:
            return None
        if month == 12:
            if year >= 9999:
                return None
            end = datetime(year + 1, 1, 1, tzinfo=timezone.utc)
        else:
            end = datetime(year, month + 1, 1, tzinfo=timezone.utc)
        return start, end

    if _FHIR_DATE.fullmatch(value):
        if require_instant:
            return None
        try:
            parsed_date = date.fromisoformat(value)
            start = datetime.combine(
                parsed_date,
                time.min,
                tzinfo=timezone.utc,
            )
            end = start + timedelta(days=1)
        except (ValueError, OverflowError):
            return None
        return start, end

    match = _FHIR_DATETIME.fullmatch(value)
    if not match:
        return None
    fraction = match.group(4)
    if fraction and len(fraction) > 6:
        return None

    try:
        parsed_datetime = datetime.fromisoformat(
            value[:-1] + "+00:00"
            if value.endswith("Z")
            else value
        )
    except ValueError:
        return None
    if parsed_datetime.tzinfo is None:
        return None

    try:
        start = parsed_datetime.astimezone(timezone.utc)
    except (ValueError, OverflowError):
        return None
    precision = (
        timedelta(seconds=1)
        if not fraction
        else timedelta(microseconds=10 ** (6 - len(fraction)))
    )
    try:
        return start, start + precision
    except OverflowError:
        return None


def _get_effective_temporal(observation):
    if "effectiveDateTime" in observation:
        effective_date = observation.get("effectiveDateTime")
        return (
            effective_date,
            _parse_fhir_temporal_interval(effective_date),
            None,
        )

    if "effectiveInstant" in observation:
        effective_date = observation.get("effectiveInstant")
        return (
            effective_date,
            _parse_fhir_temporal_interval(
                effective_date,
                require_instant=True,
            ),
            None,
        )

    period = observation.get("effectivePeriod")
    if isinstance(period, dict):
        start_value = period.get("start")
        end_value = period.get("end")
        effective_date = start_value or end_value
        start_interval = _parse_fhir_temporal_interval(start_value)
        end_interval = _parse_fhir_temporal_interval(end_value)
        if (
            start_interval is None
            or end_interval is None
            or start_interval[0] >= end_interval[1]
        ):
            return effective_date, None, period
        return (
            effective_date,
            (start_interval[0], end_interval[1]),
            period,
        )

    return None, None, None


def _temporal_relation(interval, cutoff_exclusive):
    if interval[0] >= cutoff_exclusive:
        return "after"
    if interval[1] <= cutoff_exclusive:
        return "within"
    return "insufficient"


def _parse_as_of(as_of):
    if as_of is None:
        return None
    if not isinstance(as_of, str) or not _FHIR_DATE.fullmatch(as_of):
        raise ValueError("as_of debe tener formato YYYY-MM-DD.")
    try:
        as_of_date = date.fromisoformat(as_of)
    except ValueError as error:
        raise ValueError("as_of contiene una fecha inválida.") from error
    if as_of_date.isoformat() != as_of:
        raise ValueError("as_of debe tener formato YYYY-MM-DD.")
    try:
        next_day = as_of_date + timedelta(days=1)
        return datetime.combine(
            next_day,
            time.min,
            tzinfo=timezone.utc,
        )
    except OverflowError:
        return datetime.max.replace(tzinfo=timezone.utc)


def _history_error(patient_id, as_of, code, message):
    return {
        "patient_id": patient_id,
        "as_of": as_of,
        "observations": [],
        "excluded_observations": [],
        "recovery_issues": [],
        "error": {
            "code": code,
            "message": message,
        },
    }


def _find_loinc_coding(observation, loinc_codes):
    concept = observation.get("code")
    if not isinstance(concept, dict):
        return None
    codings = concept.get("coding", [])
    if not isinstance(codings, list):
        return None
    return next(
        (
            coding
            for coding in codings
            if (
                isinstance(coding, dict)
                and coding.get("system") == LOINC_SYSTEM
                and isinstance(coding.get("code"), str)
                and coding.get("code") in loinc_codes
            )
        ),
        None,
    )


def _make_exclusion(entry, observation, reason, details=None):
    result = {
        "observation_id": observation.get("id"),
        "full_url": entry.get("fullUrl"),
        "reason": reason,
    }
    if details:
        result["details"] = details
    return result


def _history_sort_key(interval, effective_date, entry_index):
    if interval is None:
        interval = _parse_fhir_temporal_interval(effective_date)
    if interval is None:
        return (
            1,
            datetime.max.replace(tzinfo=timezone.utc),
            entry_index,
        )
    return (0, interval[0], entry_index)


def get_lab_history(
    patient_id: str,
    loinc_codes: list[str],
    as_of: str | None = None,
) -> dict:
    """Recupera todas las observaciones históricas LOINC coincidentes.

    Solo se incluyen observaciones de laboratorio con valueQuantity cuyo
    sujeto resuelve al Patient solicitado. No se normalizan unidades ni se
    interpreta comparator como si el valor censurado fuera exacto.
    """

    if not isinstance(patient_id, str) or not patient_id.strip():
        raise ValueError("patient_id debe ser una cadena no vacía.")
    if (
        not isinstance(loinc_codes, list)
        or not loinc_codes
        or any(
            not isinstance(code, str)
            or not code
            or code.strip() != code
            for code in loinc_codes
        )
    ):
        raise ValueError(
            "loinc_codes debe ser una lista no vacía de códigos "
            "representados por cadenas no vacías."
        )
    cutoff_exclusive = _parse_as_of(as_of)
    requested_codes = set(loinc_codes)

    try:
        bundle = _load_patient_bundle(patient_id)
    except AmbiguousPatientError as error:
        return _history_error(
            patient_id,
            as_of,
            "ambiguous_patient_id",
            str(error),
        )
    except FHIRSourceUnavailableError as error:
        return _history_error(
            patient_id,
            as_of,
            "source_unavailable",
            str(error),
        )
    except FHIRRepositoryError as error:
        return _history_error(
            patient_id,
            as_of,
            "bundle_recovery_error",
            str(error),
        )

    if bundle is None:
        return _history_error(
            patient_id,
            as_of,
            "patient_not_found",
            "Paciente no encontrado.",
        )

    patient = _get_patient_resource(bundle, patient_id)
    if patient is None:
        return _history_error(
            patient_id,
            as_of,
            "patient_missing_in_bundle",
            "El Bundle localizado no contiene el Patient solicitado.",
        )

    reference_index = _build_reference_index(bundle)
    history = []
    excluded = []
    recovery_issues = []
    limitations = []

    for entry_index, entry in enumerate(bundle.get("entry", [])):
        if not isinstance(entry, dict):
            continue
        observation = entry.get("resource")
        if (
            not isinstance(observation, dict)
            or observation.get("resourceType") != "Observation"
        ):
            continue
        coding = _find_loinc_coding(observation, requested_codes)
        if coding is None or not _is_laboratory_observation(observation):
            continue

        subject = observation.get("subject")
        subject_reference = (
            subject.get("reference")
            if isinstance(subject, dict)
            else None
        )
        resolved_subject, reference_error = _resolve_reference(
            subject_reference,
            reference_index,
        )
        if reference_error:
            exclusion = _make_exclusion(
                entry,
                observation,
                f"subject_reference_{reference_error}",
            )
            excluded.append(exclusion)
            recovery_issues.append(exclusion)
            continue
        if (
            resolved_subject.get("resourceType") != "Patient"
            or resolved_subject.get("id") != patient_id
        ):
            excluded.append(
                _make_exclusion(
                    entry,
                    observation,
                    "subject_patient_mismatch",
                )
            )
            continue

        status = observation.get("status")
        if (
            not isinstance(status, str)
            or status not in SUPPORTED_OBSERVATION_STATUSES
        ):
            excluded.append(
                _make_exclusion(
                    entry,
                    observation,
                    "unsupported_status",
                )
            )
            continue

        quantity = observation.get("valueQuantity")
        if not isinstance(quantity, dict):
            excluded.append(
                _make_exclusion(
                    entry,
                    observation,
                    "unsupported_value_type",
                )
            )
            continue

        effective_date, effective_interval, effective_period = (
            _get_effective_temporal(observation)
        )
        issued = observation.get("issued")
        issued_interval = _parse_fhir_temporal_interval(
            issued,
            require_instant=True,
        )

        if cutoff_exclusive is not None:
            temporal_details = []
            future_details = []
            if effective_interval is None:
                temporal_details.append("effective[x]")
            else:
                relation = _temporal_relation(
                    effective_interval,
                    cutoff_exclusive,
                )
                if relation == "after":
                    future_details.append("effective[x]")
                elif relation == "insufficient":
                    temporal_details.append("effective[x]")

            if issued_interval is None:
                temporal_details.append("issued")
            else:
                relation = _temporal_relation(
                    issued_interval,
                    cutoff_exclusive,
                )
                if relation == "after":
                    future_details.append("issued")
                elif relation == "insufficient":
                    temporal_details.append("issued")

            if future_details:
                excluded.append(
                    _make_exclusion(
                        entry,
                        observation,
                        "after_as_of",
                        future_details,
                    )
                )
                continue
            if temporal_details:
                excluded.append(
                    _make_exclusion(
                        entry,
                        observation,
                        "insufficient_temporal_information",
                        temporal_details,
                    )
                )
                continue
        elif effective_interval is None:
            limitation = {
                "observation_id": observation.get("id"),
                "full_url": entry.get("fullUrl"),
                "reason": "clinical_time_unavailable_or_unsupported",
            }
            limitations.append(limitation)

        display = coding.get("display")
        if not display:
            display = _get_display(observation.get("code"))
        quantity_metadata = {
            key: value
            for key, value in quantity.items()
            if key not in {"value", "unit", "code", "system"}
        }
        result = {
            "observation_id": observation.get("id"),
            "full_url": entry.get("fullUrl"),
            "code": coding.get("code"),
            "code_system": coding.get("system"),
            "display": display,
            "value": quantity.get("value"),
            "unit": quantity.get("unit"),
            "unit_code": quantity.get("code"),
            "unit_system": quantity.get("system"),
            "effective_date": effective_date,
            "effective_period": effective_period,
            "issued": issued,
            "status": observation.get("status"),
            "subject_reference": subject_reference,
            "encounter_reference": (
                observation.get("encounter", {}).get("reference")
                if isinstance(observation.get("encounter"), dict)
                else None
            ),
            "reference_range": observation.get("referenceRange"),
            "comparator": quantity.get("comparator"),
            "value_quantity_metadata": quantity_metadata,
        }
        history.append(
            (
                _history_sort_key(
                    effective_interval,
                    effective_date,
                    entry_index,
                ),
                result,
            )
        )

    history.sort(key=lambda item: item[0])
    return {
        "patient_id": patient_id,
        "as_of": as_of,
        "observations": [
            result
            for _, result in history
        ],
        "excluded_observations": excluded,
        "recovery_issues": recovery_issues,
        "limitations": limitations,
    }