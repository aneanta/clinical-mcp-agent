"""Base de conocimiento estática de los criterios de clasificación EULAR/ACR 2019.

Este módulo describe criterios y requisitos de evidencia. No implementa una
evaluación clínica ni calcula puntuaciones.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Final, Mapping


class CriterionDomain(str, Enum):
    """Identificadores internos de los dominios clínicos e inmunológicos."""

    CONSTITUTIONAL = "constitutional"
    HEMATOLOGIC = "hematologic"
    NEUROPSYCHIATRIC = "neuropsychiatric"
    MUCOCUTANEOUS = "mucocutaneous"
    SEROSAL = "serosal"
    MUSCULOSKELETAL = "musculoskeletal"
    RENAL = "renal"
    ANTIPHOSPHOLIPID_ANTIBODIES = "antiphospholipid_antibodies"
    COMPLEMENT_PROTEINS = "complement_proteins"
    SLE_SPECIFIC_ANTIBODIES = "sle_specific_antibodies"


CLINICAL_DOMAINS: frozenset[CriterionDomain] = frozenset(
    {
        CriterionDomain.CONSTITUTIONAL,
        CriterionDomain.HEMATOLOGIC,
        CriterionDomain.NEUROPSYCHIATRIC,
        CriterionDomain.MUCOCUTANEOUS,
        CriterionDomain.SEROSAL,
        CriterionDomain.MUSCULOSKELETAL,
        CriterionDomain.RENAL,
    }
)

IMMUNOLOGIC_DOMAINS: frozenset[CriterionDomain] = frozenset(
    {
        CriterionDomain.ANTIPHOSPHOLIPID_ANTIBODIES,
        CriterionDomain.COMPLEMENT_PROTEINS,
        CriterionDomain.SLE_SPECIFIC_ANTIBODIES,
    }
)

DOMAIN_NAMES_ES: Final[Mapping[CriterionDomain, str]] = MappingProxyType(
    {
        CriterionDomain.CONSTITUTIONAL: "Constitucional",
        CriterionDomain.HEMATOLOGIC: "Hematológico",
        CriterionDomain.NEUROPSYCHIATRIC: "Neuropsiquiátrico",
        CriterionDomain.MUCOCUTANEOUS: "Mucocutáneo",
        CriterionDomain.SEROSAL: "Seroso",
        CriterionDomain.MUSCULOSKELETAL: "Musculoesquelético",
        CriterionDomain.RENAL: "Renal",
        CriterionDomain.ANTIPHOSPHOLIPID_ANTIBODIES: "Anticuerpos antifosfolípidos",
        CriterionDomain.COMPLEMENT_PROTEINS: "Proteínas del complemento",
        CriterionDomain.SLE_SPECIFIC_ANTIBODIES: "Anticuerpos específicos de LES",
    }
)


class EvidenceType(str, Enum):
    """Tipos generales de evidencia requeridos por los criterios."""

    ANTIBODY_ASSAY = "antibody_assay"
    CLINICAL_ASSESSMENT = "clinical_assessment"
    CLINICIAN_OBSERVATION = "clinician_observation"
    ECG = "ecg"
    HISTOPATHOLOGY = "histopathology"
    IMAGING = "imaging"
    LABORATORY_RESULT = "laboratory_result"
    PHYSICAL_EXAMINATION = "physical_examination"
    TEMPERATURE_MEASUREMENT = "temperature_measurement"
    URINE_MEASUREMENT = "urine_measurement"


class ComparisonOperator(str, Enum):
    """Operadores de umbral; el valor se conserva como texto para evitar conversiones."""

    GREATER_THAN = ">"
    GREATER_THAN_OR_EQUAL = ">="
    LESS_THAN = "<"
    BELOW_LABORATORY_LOWER_LIMIT = "below_laboratory_lower_limit"


class LogicalOperator(str, Enum):
    """Composición explícita de requisitos clínicos compuestos."""

    ALL_OF = "all_of"
    ANY_OF = "any_of"
    AT_LEAST = "at_least"


@dataclass(frozen=True)
class ThresholdRequirement:
    """Umbral con su operador y unidad, sin normalización implícita."""

    operator: ComparisonOperator
    value: str
    unit: str


# Los criterios pueden cumplirse en momentos distintos, pero no se deben combinar
# automáticamente componentes de episodios clínicos no relacionados.
# Los requisitos de técnica analítica deben corresponder al resultado concreto evaluado.
@dataclass(frozen=True)
class EvidenceRequirement:
    """Requisito de evidencia; los nodos compuestos preservan AND, OR y cardinalidad."""

    requirement_id: str
    description: str
    evidence_types: tuple[EvidenceType, ...] = ()
    threshold: ThresholdRequirement | None = None
    operator: LogicalOperator | None = None
    components: tuple[EvidenceRequirement, ...] = ()
    required_count: int | None = None


@dataclass(frozen=True)
class BibliographicReference:
    """Referencia científica asociada a la definición y ponderación."""

    authors: str
    year: int
    title: str
    journal: str
    volume: str
    issue: str
    pages: str
    doi: str
    url: str


@dataclass(frozen=True)
class EntryCriterion:
    """Criterio de entrada obligatorio, independiente de los criterios ponderados."""

    criterion_id: str
    name: str
    definition: str
    evidence_requirement: EvidenceRequirement
    recommendations: tuple[str, ...]
    reference: BibliographicReference


@dataclass(frozen=True)
class WeightedCriterion:
    """Criterio aditivo oficial y su puntuación simplificada."""

    criterion_id: str
    name: str
    domain: CriterionDomain
    clinical_definition: str
    score: int
    evidence_requirement: EvidenceRequirement
    # La presencia de una manifestación y su atribución clínica son conceptos independientes.
    # Los requisitos escritos aquí son vinculantes, aunque se almacenen como texto.
    # Los requisitos condicionales, como una biopsia cutánea, deben evaluarse antes
    # de considerar satisfecho el criterio.
    additional_requirements: tuple[str, ...]
    reference: BibliographicReference


@dataclass(frozen=True)
class ProtocolPrinciples:
    """Principios generales publicados para aplicar la clasificación."""

    entry_criterion_id: str
    entry_criterion_required: bool
    minimum_score: int
    score_operator: ComparisonOperator
    at_least_one_clinical_criterion: bool
    count_only_highest_scoring_item_per_domain: bool
    manifestations_must_be_simultaneous: bool
    exclude_if_another_explanation_is_more_likely: bool
    intended_use: str


@dataclass(frozen=True)
class ClassificationKnowledgeBase:
    """Metadatos y datos estáticos; no contiene un evaluador."""

    source: BibliographicReference
    version: str
    entry_criterion: EntryCriterion
    domains: tuple[CriterionDomain, ...]
    weighted_criteria: tuple[WeightedCriterion, ...]
    principles: ProtocolPrinciples
    statement: str


BIBLIOGRAPHIC_REFERENCE: Final[BibliographicReference] = BibliographicReference(
    authors="Aringer M, Costenbader KH, Daikh D, et al.",
    year=2019,
    title="2019 EULAR/ACR Classification Criteria for Systemic Lupus Erythematosus",
    journal="Arthritis & Rheumatology",
    volume="71",
    issue="9",
    pages="1400-1412",
    doi="10.1002/art.40930",
    url="https://pmc.ncbi.nlm.nih.gov/articles/PMC6827566/",
)


_ANA_ENTRY: Final[EntryCriterion] = EntryCriterion(
    criterion_id="ana_entry_criterion",
    name="ANA positivo",
    definition=(
        "Anticuerpos antinucleares (ANA) con título >=1:80 en células HEp-2, "
        "o una prueba ANA equivalente positiva, al menos una vez."
    ),
    evidence_requirement=EvidenceRequirement(
        requirement_id="ana_entry_requirement",
        description="Al menos una de las siguientes vías de entrada ANA.",
        operator=LogicalOperator.ANY_OF,
        components=(
            EvidenceRequirement(
                requirement_id="ana_hep2_titer_requirement",
                description="ANA en células HEp-2 con título >=1:80.",
                evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                threshold=ThresholdRequirement(
                    operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                    value="1:80",
                    unit="título ANA en células HEp-2",
                ),
            ),
            EvidenceRequirement(
                requirement_id="ana_equivalent_positive_test",
                description="Prueba ANA equivalente positiva.",
                evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
            ),
        ),
    ),
    recommendations=(
        "El criterio debe haberse cumplido al menos una vez.",
        (
            "Se recomienda encarecidamente inmunofluorescencia en células HEp-2 "
            "o un inmunoensayo de cribado ANA en fase sólida con rendimiento "
            "al menos equivalente."
        ),
        "La técnica recomendada no debe confundirse con un requisito adicional de puntuación.",
    ),
    reference=BIBLIOGRAPHIC_REFERENCE,
)


_WEIGHTED_CRITERIA: Final[tuple[WeightedCriterion, ...]] = (
    WeightedCriterion(
        criterion_id="fever",
        name="Fiebre",
        domain=CriterionDomain.CONSTITUTIONAL,
        clinical_definition="Temperatura corporal superior a 38,3 °C.",
        score=2,
        evidence_requirement=EvidenceRequirement(
            requirement_id="fever_temperature_requirement",
            description="Temperatura corporal medida.",
            evidence_types=(EvidenceType.TEMPERATURE_MEASUREMENT,),
            threshold=ThresholdRequirement(
                operator=ComparisonOperator.GREATER_THAN,
                value="38.3",
                unit="°C",
            ),
        ),
        additional_requirements=("No contar si otra explicación es más probable.",),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="leukopenia",
        name="Leucopenia",
        domain=CriterionDomain.HEMATOLOGIC,
        clinical_definition="Recuento de leucocitos inferior a 4.000/mm³.",
        score=3,
        evidence_requirement=EvidenceRequirement(
            requirement_id="leukopenia_wbc_count_requirement",
            description="Recuento de leucocitos en sangre.",
            evidence_types=(EvidenceType.LABORATORY_RESULT,),
            threshold=ThresholdRequirement(
                operator=ComparisonOperator.LESS_THAN,
                value="4000",
                unit="leucocitos/mm³",
            ),
        ),
        additional_requirements=("El criterio se refiere a un recuento inferior a 4.000/mm³.",),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="thrombocytopenia",
        name="Trombocitopenia",
        domain=CriterionDomain.HEMATOLOGIC,
        clinical_definition="Recuento de plaquetas inferior a 100.000/mm³.",
        score=4,
        evidence_requirement=EvidenceRequirement(
            requirement_id="thrombocytopenia_platelet_count_requirement",
            description="Recuento de plaquetas en sangre.",
            evidence_types=(EvidenceType.LABORATORY_RESULT,),
            threshold=ThresholdRequirement(
                operator=ComparisonOperator.LESS_THAN,
                value="100000",
                unit="plaquetas/mm³",
            ),
        ),
        additional_requirements=(),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="autoimmune_hemolysis",
        name="Hemólisis autoinmune",
        domain=CriterionDomain.HEMATOLOGIC,
        clinical_definition=(
            "Evidencia de hemólisis (por ejemplo, reticulocitosis, haptoglobina "
            "baja, bilirrubina indirecta elevada o LDH elevada) y prueba de "
            "Coombs positiva, también denominada prueba de antiglobulina directa."
        ),
        score=4,
        evidence_requirement=EvidenceRequirement(
            requirement_id="autoimmune_hemolysis_all_requirements",
            description="Evidencia de hemólisis junto con Coombs directo positivo.",
            operator=LogicalOperator.ALL_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="autoimmune_hemolysis_evidence",
                    description=(
                        "Evidencia de hemólisis; los hallazgos enumerados son "
                        "ejemplos, no una lista que deba cumplirse íntegramente."
                    ),
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT, EvidenceType.LABORATORY_RESULT),
                ),
                EvidenceRequirement(
                    requirement_id="autoimmune_hemolysis_direct_coombs",
                    description="Prueba de Coombs (antiglobulina directa) positiva.",
                    evidence_types=(EvidenceType.LABORATORY_RESULT,),
                ),
            ),
        ),
        additional_requirements=(
            "La evidencia de hemólisis y el Coombs directo positivo son requisitos conjuntos.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="delirium",
        name="Delirio",
        domain=CriterionDomain.NEUROPSYCHIATRIC,
        clinical_definition=(
            "Cambio de conciencia o nivel de alerta con menor capacidad de "
            "atención; desarrollo en horas y menos de 2 días; fluctuación "
            "durante el día; y cambio cognitivo agudo/subagudo o cambio de "
            "conducta, ánimo o afecto."
        ),
        score=2,
        evidence_requirement=EvidenceRequirement(
            requirement_id="delirium_all_requirements",
            description="Todos los elementos comunes y al menos una de las dos alternativas finales.",
            operator=LogicalOperator.ALL_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="delirium_attention_change",
                    description="Cambio de conciencia o alerta con menor capacidad para focalizar la atención.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                ),
                EvidenceRequirement(
                    requirement_id="delirium_rapid_onset",
                    description="Desarrollo de los síntomas en horas y en menos de 2 días.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.LESS_THAN,
                        value="2",
                        unit="días desde el inicio de los síntomas",
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="delirium_symptom_fluctuation",
                    description="Fluctuación de los síntomas a lo largo del día.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                ),
                EvidenceRequirement(
                    requirement_id="delirium_cognitive_or_behavioral_change",
                    description="Cambio cognitivo agudo/subagudo o cambio de conducta, ánimo o afecto.",
                    operator=LogicalOperator.ANY_OF,
                    components=(
                        EvidenceRequirement(
                            requirement_id="delirium_cognitive_change",
                            description="Cambio agudo/subagudo de cognición, por ejemplo, déficit de memoria o desorientación.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                        ),
                        EvidenceRequirement(
                            requirement_id="delirium_behavioral_change",
                            description="Cambio de conducta, ánimo o afecto, por ejemplo, inquietud o inversión del ciclo sueño-vigilia.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                        ),
                    ),
                ),
            ),
        ),
        additional_requirements=(),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="psychosis",
        name="Psicosis",
        domain=CriterionDomain.NEUROPSYCHIATRIC,
        clinical_definition="Delirios y/o alucinaciones sin conciencia de su carácter irreal y ausencia de delirio.",
        score=3,
        evidence_requirement=EvidenceRequirement(
            requirement_id="psychosis_all_requirements",
            description="Delirios o alucinaciones sin conciencia de ellos y ausencia de delirio.",
            operator=LogicalOperator.ALL_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="psychosis_delusions_or_hallucinations",
                    description="Delirios y/o alucinaciones sin conciencia de su carácter irreal.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                ),
                EvidenceRequirement(
                    requirement_id="psychosis_absence_of_delirium",
                    description="Ausencia de delirio.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                ),
            ),
        ),
        additional_requirements=("La ausencia de delirio forma parte de la definición.",),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="seizure",
        name="Convulsión",
        domain=CriterionDomain.NEUROPSYCHIATRIC,
        clinical_definition="Convulsión primaria generalizada o parcial/focal.",
        score=5,
        evidence_requirement=EvidenceRequirement(
            requirement_id="seizure_primary_type",
            description="Convulsión primaria generalizada o parcial/focal.",
            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
        ),
        additional_requirements=(),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="non_scarring_alopecia",
        name="Alopecia no cicatricial",
        domain=CriterionDomain.MUCOCUTANEOUS,
        clinical_definition="Alopecia no cicatricial observada por un profesional clínico.",
        score=2,
        evidence_requirement=EvidenceRequirement(
            requirement_id="non_scarring_alopecia_observed",
            description="Alopecia no cicatricial observada por un profesional clínico.",
            evidence_types=(EvidenceType.CLINICIAN_OBSERVATION,),
        ),
        additional_requirements=(
            "La observación puede incluir exploración física o revisión de una fotografía.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="oral_ulcers",
        name="Úlceras orales",
        domain=CriterionDomain.MUCOCUTANEOUS,
        clinical_definition="Úlceras orales observadas por un profesional clínico.",
        score=2,
        evidence_requirement=EvidenceRequirement(
            requirement_id="oral_ulcers_observed",
            description="Úlceras orales observadas por un profesional clínico.",
            evidence_types=(EvidenceType.CLINICIAN_OBSERVATION,),
        ),
        additional_requirements=(
            "La observación puede incluir exploración física o revisión de una fotografía.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="subacute_cutaneous_or_discoid_lupus",
        name="Lupus cutáneo subagudo o discoide",
        domain=CriterionDomain.MUCOCUTANEOUS,
        clinical_definition=(
            "Lupus cutáneo subagudo observado clínicamente: erupción anular o "
            "papuloescamosa (psoriasiforme), habitualmente fotodistribuida. "
            "Lupus discoide observado clínicamente: lesiones eritemato-violáceas "
            "con cambios secundarios como cicatriz atrófica, discromía o "
            "hiperqueratosis/obstrucción folicular, a menudo en cuero cabelludo "
            "y con posible alopecia cicatricial."
        ),
        score=4,
        evidence_requirement=EvidenceRequirement(
            requirement_id="scle_or_discoid_lupus_requirement",
            description="Hallazgos clínicos de lupus cutáneo subagudo o lupus discoide.",
            operator=LogicalOperator.ANY_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="subacute_cutaneous_lupus_findings",
                    description="Lupus cutáneo subagudo con morfología clínica definida.",
                    evidence_types=(EvidenceType.CLINICIAN_OBSERVATION,),
                ),
                EvidenceRequirement(
                    requirement_id="discoid_lupus_findings",
                    description="Lupus discoide con morfología clínica definida.",
                    evidence_types=(EvidenceType.CLINICIAN_OBSERVATION,),
                ),
            ),
        ),
        additional_requirements=(
            "Si se realiza biopsia cutánea, deben estar presentes los cambios típicos.",
            (
                "En lupus cutáneo subagudo, los cambios típicos incluyen dermatitis "
                "de interfase vacuolar con infiltrado linfocítico-histiocítico "
                "perivascular, a menudo con mucina dérmica."
            ),
            (
                "En lupus discoide, los cambios típicos incluyen dermatitis de "
                "interfase vacuolar con infiltrado linfocítico-histiocítico "
                "perivascular y/o periappendageal. En cuero cabelludo pueden "
                "observarse tapones de queratina folicular; en lesiones de larga "
                "evolución, depósitos de mucina y engrosamiento de membrana basal."
            ),
            "La observación clínica puede incluir exploración física o revisión de una fotografía.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="acute_cutaneous_lupus",
        name="Lupus cutáneo agudo",
        domain=CriterionDomain.MUCOCUTANEOUS,
        clinical_definition=(
            "Erupción malar o erupción maculopapular generalizada observada "
            "por un profesional clínico."
        ),
        score=6,
        evidence_requirement=EvidenceRequirement(
            requirement_id="acute_cutaneous_lupus_rash_requirement",
            description="Erupción malar o erupción maculopapular generalizada observada clínicamente.",
            operator=LogicalOperator.ANY_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="acute_cutaneous_malar_rash",
                    description="Erupción malar.",
                    evidence_types=(EvidenceType.CLINICIAN_OBSERVATION,),
                ),
                EvidenceRequirement(
                    requirement_id="acute_cutaneous_generalized_maculopapular_rash",
                    description="Erupción maculopapular generalizada.",
                    evidence_types=(EvidenceType.CLINICIAN_OBSERVATION,),
                ),
            ),
        ),
        additional_requirements=(
            (
                "Si se realiza biopsia cutánea, deben estar presentes los cambios "
                "típicos: dermatitis de interfase vacuolar con infiltrado "
                "linfocítico-histiocítico perivascular, a menudo con mucina dérmica; "
                "puede haber infiltrado neutrofílico perivascular al inicio."
            ),
            "La observación clínica puede incluir exploración física o revisión de una fotografía.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="pleural_or_pericardial_effusion",
        name="Derrame pleural o pericárdico",
        domain=CriterionDomain.SEROSAL,
        clinical_definition="Evidencia por imagen de derrame pleural y/o pericárdico.",
        score=5,
        evidence_requirement=EvidenceRequirement(
            requirement_id="serosal_effusion_imaging",
            description="Evidencia por imagen de derrame pleural, pericárdico o ambos.",
            evidence_types=(EvidenceType.IMAGING,),
        ),
        additional_requirements=(
            "La imagen puede incluir ecografía, radiografía, CT o MRI.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="acute_pericarditis",
        name="Pericarditis aguda",
        domain=CriterionDomain.SEROSAL,
        clinical_definition=(
            "Al menos 2 de 4 hallazgos: dolor torácico pericárdico; roce "
            "pericárdico; ECG con elevación difusa nueva del ST o depresión "
            "del PR; derrame pericárdico nuevo o agravado por imagen."
        ),
        score=6,
        evidence_requirement=EvidenceRequirement(
            requirement_id="acute_pericarditis_two_of_four",
            description="Al menos dos de los cuatro hallazgos especificados.",
            operator=LogicalOperator.AT_LEAST,
            required_count=2,
            components=(
                EvidenceRequirement(
                    requirement_id="acute_pericarditis_pericardial_pain",
                    description="Dolor torácico pericárdico; típicamente agudo, peor con inspiración y mejor al inclinarse hacia delante.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                ),
                EvidenceRequirement(
                    requirement_id="acute_pericarditis_pericardial_rub",
                    description="Roce pericárdico.",
                    evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                ),
                EvidenceRequirement(
                    requirement_id="acute_pericarditis_ecg_changes",
                    description="ECG con elevación difusa nueva del ST o depresión del PR.",
                    evidence_types=(EvidenceType.ECG,),
                ),
                EvidenceRequirement(
                    requirement_id="acute_pericarditis_new_or_worsened_effusion",
                    description="Derrame pericárdico nuevo o agravado en imagen.",
                    evidence_types=(EvidenceType.IMAGING,),
                ),
            ),
        ),
        additional_requirements=(
            "La definición requiere al menos dos, no necesariamente los cuatro, hallazgos.",
            "La imagen puede incluir ecografía, radiografía, CT o MRI.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="joint_involvement",
        name="Afectación articular",
        domain=CriterionDomain.MUSCULOSKELETAL,
        clinical_definition=(
            "Sinovitis en al menos 2 articulaciones, caracterizada por "
            "inflamación o derrame; O bien sensibilidad en al menos 2 "
            "articulaciones y rigidez matutina de al menos 30 minutos."
        ),
        score=6,
        evidence_requirement=EvidenceRequirement(
            requirement_id="joint_involvement_either_pathway",
            description="Una de las dos alternativas clínicas completas.",
            operator=LogicalOperator.ANY_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="joint_synovitis_swelling_or_effusion_pathway",
                    description="Sinovitis en al menos 2 articulaciones, con inflamación o derrame.",
                    operator=LogicalOperator.ALL_OF,
                    components=(
                        EvidenceRequirement(
                            requirement_id="joint_synovitis_present",
                            description="Sinovitis.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                        ),
                        EvidenceRequirement(
                            requirement_id="joint_synovitis_at_least_two_joints",
                            description="Sinovitis que afecta al menos a 2 articulaciones.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                            threshold=ThresholdRequirement(
                                operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                                value="2",
                                unit="articulaciones",
                            ),
                        ),
                        EvidenceRequirement(
                            requirement_id="joint_swelling_or_effusion_present",
                            description="Inflamación o derrame articular.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                        ),
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="joint_tenderness_and_morning_stiffness",
                    description="Sensibilidad en al menos 2 articulaciones y rigidez matutina de al menos 30 minutos.",
                    operator=LogicalOperator.ALL_OF,
                    components=(
                        EvidenceRequirement(
                            requirement_id="joint_tenderness_at_least_two_joints",
                            description="Sensibilidad en al menos 2 articulaciones.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                            threshold=ThresholdRequirement(
                                operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                                value="2",
                                unit="articulaciones",
                            ),
                        ),
                        EvidenceRequirement(
                            requirement_id="joint_morning_stiffness_at_least_thirty_minutes",
                            description="Rigidez matutina de al menos 30 minutos.",
                            evidence_types=(EvidenceType.CLINICAL_ASSESSMENT,),
                            threshold=ThresholdRequirement(
                                operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                                value="30",
                                unit="minutos",
                            ),
                        ),
                    ),
                ),
            ),
        ),
        additional_requirements=(
            "Las dos alternativas están unidas por OR; no deben reducirse a una única comparación numérica.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="proteinuria",
        name="Proteinuria",
        domain=CriterionDomain.RENAL,
        clinical_definition="Proteinuria superior a 0,5 g/24 h.",
        score=4,
        evidence_requirement=EvidenceRequirement(
            requirement_id="proteinuria_measurement_path",
            description="Una de las vías de medición indicadas para proteinuria.",
            operator=LogicalOperator.ANY_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="proteinuria_24_hour_measurement",
                    description="Proteinuria en orina de 24 horas.",
                    evidence_types=(EvidenceType.URINE_MEASUREMENT,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.GREATER_THAN,
                        value="0.5",
                        unit="g/24 h",
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="proteinuria_spot_ratio_measurement",
                    description="Cociente proteína/creatinina en muestra puntual equivalente.",
                    evidence_types=(EvidenceType.URINE_MEASUREMENT,),
                ),
            ),
        ),
        additional_requirements=(
            "Se acepta orina de 24 horas o un cociente proteína/creatinina puntual equivalente.",
            "El artículo no proporciona un umbral numérico para el cociente puntual equivalente.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="class_ii_or_v_lupus_nephritis",
        name="Nefritis lúpica clase II o V en biopsia renal",
        domain=CriterionDomain.RENAL,
        clinical_definition=(
            "Biopsia renal clasificada como clase II o V según ISN/RPS 2003. "
            "Clase II: hipercelularidad mesangial pura de cualquier grado o "
            "expansión de matriz mesangial en microscopía óptica, con depósito "
            "inmunitario mesangial; pueden verse algunos depósitos subepiteliales "
            "o subendoteliales aislados por inmunofluorescencia o microscopía "
            "electrónica, pero no por microscopía óptica. Clase V: depósitos "
            "inmunitarios subepiteliales globales o segmentarios, o sus secuelas "
            "morfológicas, por microscopía óptica y por inmunofluorescencia o "
            "microscopía electrónica, con o sin alteraciones mesangiales."
        ),
        score=8,
        evidence_requirement=EvidenceRequirement(
            requirement_id="renal_biopsy_class_ii_or_v",
            description="Informe histopatológico de biopsia renal compatible con clase II o clase V ISN/RPS 2003.",
            evidence_types=(EvidenceType.HISTOPATHOLOGY,),
        ),
        additional_requirements=(
            "Requiere clasificación histopatológica de biopsia renal según ISN/RPS 2003.",
            "Las clases II y V forman una alternativa dentro de este criterio; no son dos criterios sumables.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="class_iii_or_iv_lupus_nephritis",
        name="Nefritis lúpica clase III o IV en biopsia renal",
        domain=CriterionDomain.RENAL,
        clinical_definition=(
            "Biopsia renal clasificada como clase III o IV según ISN/RPS 2003. "
            "Clase III: glomerulonefritis endo- o extracapilar focal, segmentaria "
            "o global, activa o inactiva, que afecta a menos del 50 % de todos "
            "los glomérulos, típicamente con depósitos inmunitarios "
            "subendoteliales focales, con o sin alteraciones mesangiales. "
            "Clase IV: glomerulonefritis endo- o extracapilar difusa, segmentaria "
            "o global, activa o inactiva, que afecta al menos al 50 % de todos "
            "los glomérulos, típicamente con depósitos inmunitarios "
            "subendoteliales difusos, con o sin alteraciones mesangiales; "
            "incluye depósitos difusos en asa de alambre con poca o ninguna "
            "proliferación glomerular."
        ),
        score=10,
        evidence_requirement=EvidenceRequirement(
            requirement_id="renal_biopsy_class_iii_or_iv",
            description="Informe histopatológico de biopsia renal compatible con clase III o clase IV ISN/RPS 2003.",
            evidence_types=(EvidenceType.HISTOPATHOLOGY,),
        ),
        additional_requirements=(
            "Requiere clasificación histopatológica de biopsia renal según ISN/RPS 2003.",
            "Las clases III y IV forman una alternativa dentro de este criterio; no son dos criterios sumables.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="antiphospholipid_antibodies",
        name="Anticuerpos antifosfolípidos positivos",
        domain=CriterionDomain.ANTIPHOSPHOLIPID_ANTIBODIES,
        clinical_definition=(
            "Anticardiolipina IgA, IgG o IgM a título medio/alto (>40 APL, GPL "
            "o MPL, o >percentil 99), O anticuerpos anti-beta-2-glicoproteína I "
            "IgA, IgG o IgM positivos, O anticoagulante lúpico positivo."
        ),
        score=2,
        evidence_requirement=EvidenceRequirement(
            requirement_id="antiphospholipid_any_evidence_path",
            description="Una de las vías de evidencia antifosfolípida especificadas.",
            operator=LogicalOperator.ANY_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="anticardiolipin_above_forty_units",
                    description="Anticardiolipina IgA, IgG o IgM >40 APL/GPL/MPL.",
                    evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.GREATER_THAN,
                        value="40",
                        unit="APL, GPL o MPL",
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="anticardiolipin_above_ninety_ninth_percentile",
                    description="Anticardiolipina IgA, IgG o IgM >percentil 99.",
                    evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.GREATER_THAN,
                        value="99",
                        unit="percentil",
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="anti_beta_2_glycoprotein_one_positive",
                    description="Anticuerpos anti-beta-2-glicoproteína I IgA, IgG o IgM positivos.",
                    evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                ),
                EvidenceRequirement(
                    requirement_id="lupus_anticoagulant_positive",
                    description="Anticoagulante lúpico positivo.",
                    evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                ),
            ),
        ),
        additional_requirements=(
            "Las opciones de anticardiolipina, anti-beta-2-glicoproteína I y anticoagulante lúpico están unidas por OR.",
            "Para anticardiolipina, >40 APL/GPL/MPL o >percentil 99 satisface el requisito de título medio/alto.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="low_c3_or_c4",
        name="C3 o C4 bajo",
        domain=CriterionDomain.COMPLEMENT_PROTEINS,
        clinical_definition="C3 O C4 por debajo del límite inferior de normalidad.",
        score=3,
        evidence_requirement=EvidenceRequirement(
            requirement_id="low_c3_or_c4_either_component",
            description="C3 o C4 por debajo de su límite inferior de normalidad.",
            operator=LogicalOperator.ANY_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="low_c3_or_c4_c3_below_reference",
                    description="C3 por debajo del límite inferior de normalidad.",
                    evidence_types=(EvidenceType.LABORATORY_RESULT,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.BELOW_LABORATORY_LOWER_LIMIT,
                        value="límite inferior de normalidad",
                        unit="intervalo de referencia del laboratorio para C3",
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="low_c3_or_c4_c4_below_reference",
                    description="C4 por debajo del límite inferior de normalidad.",
                    evidence_types=(EvidenceType.LABORATORY_RESULT,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.BELOW_LABORATORY_LOWER_LIMIT,
                        value="límite inferior de normalidad",
                        unit="intervalo de referencia del laboratorio para C4",
                    ),
                ),
            ),
        ),
        additional_requirements=(
            "El artículo no establece un valor numérico universal; se refiere al límite inferior de normalidad.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="low_c3_and_c4",
        name="C3 y C4 bajos",
        domain=CriterionDomain.COMPLEMENT_PROTEINS,
        clinical_definition="Tanto C3 COMO C4 por debajo de sus respectivos límites inferiores de normalidad.",
        score=4,
        evidence_requirement=EvidenceRequirement(
            requirement_id="low_c3_and_c4_both_components",
            description="C3 y C4 por debajo de sus respectivos límites inferiores de normalidad.",
            operator=LogicalOperator.ALL_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="low_c3_and_c4_c3_below_reference",
                    description="C3 por debajo del límite inferior de normalidad.",
                    evidence_types=(EvidenceType.LABORATORY_RESULT,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.BELOW_LABORATORY_LOWER_LIMIT,
                        value="límite inferior de normalidad",
                        unit="intervalo de referencia del laboratorio para C3",
                    ),
                ),
                EvidenceRequirement(
                    requirement_id="low_c3_and_c4_c4_below_reference",
                    description="C4 por debajo del límite inferior de normalidad.",
                    evidence_types=(EvidenceType.LABORATORY_RESULT,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.BELOW_LABORATORY_LOWER_LIMIT,
                        value="límite inferior de normalidad",
                        unit="intervalo de referencia del laboratorio para C4",
                    ),
                ),
            ),
        ),
        additional_requirements=(
            "Se requieren ambos componentes bajos; no equivale al criterio C3 o C4 bajo.",
            "El artículo no establece valores numéricos universales para los límites inferiores.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="anti_dsdna_antibodies",
        name="Anticuerpos anti-dsDNA",
        domain=CriterionDomain.SLE_SPECIFIC_ANTIBODIES,
        clinical_definition=(
            "Anticuerpos anti-dsDNA medidos mediante un inmunoensayo con "
            "especificidad demostrada >=90 % para LES frente a controles de "
            "enfermedades relevantes."
        ),
        score=6,
        evidence_requirement=EvidenceRequirement(
            requirement_id="anti_dsdna_positive_with_assay_specificity",
            description="Anticuerpos anti-dsDNA positivos y ensayo que cumple el requisito de especificidad.",
            operator=LogicalOperator.ALL_OF,
            components=(
                EvidenceRequirement(
                    requirement_id="anti_dsdna_antibody_positive",
                    description="Anticuerpos anti-dsDNA positivos.",
                    evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                ),
                EvidenceRequirement(
                    requirement_id="anti_dsdna_assay_specificity_at_least_ninety_percent",
                    description=(
                        "Especificidad demostrada del inmunoensayo para LES "
                        "frente a controles de enfermedades relevantes."
                    ),
                    evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
                    threshold=ThresholdRequirement(
                        operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
                        value="90",
                        unit="% de especificidad",
                    ),
                ),
            ),
        ),
        additional_requirements=(
            (
                "El inmunoensayo debe tener especificidad demostrada >=90 % para "
                "LES frente a controles de enfermedades relevantes."
            ),
            "El porcentaje es un requisito de rendimiento del ensayo, no un título de anticuerpo del paciente.",
        ),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
    WeightedCriterion(
        criterion_id="anti_smith_antibodies",
        name="Anticuerpos anti-Smith (Sm)",
        domain=CriterionDomain.SLE_SPECIFIC_ANTIBODIES,
        clinical_definition="Anticuerpos anti-Smith (Sm) positivos.",
        score=6,
        evidence_requirement=EvidenceRequirement(
            requirement_id="anti_smith_antibody_positive",
            description="Anticuerpos anti-Smith (Sm) positivos.",
            evidence_types=(EvidenceType.ANTIBODY_ASSAY,),
        ),
        additional_requirements=(),
        reference=BIBLIOGRAPHIC_REFERENCE,
    ),
)


_PRINCIPLES: Final[ProtocolPrinciples] = ProtocolPrinciples(
    entry_criterion_id="ana_entry_criterion",
    entry_criterion_required=True,
    minimum_score=10,
    score_operator=ComparisonOperator.GREATER_THAN_OR_EQUAL,
    at_least_one_clinical_criterion=True,
    count_only_highest_scoring_item_per_domain=True,
    manifestations_must_be_simultaneous=False,
    exclude_if_another_explanation_is_more_likely=True,
    intended_use=(
        "Clasificación de pacientes para investigación; estos criterios no "
        "constituyen criterios diagnósticos ni sustituyen el juicio clínico."
    ),
)


EULAR_ACR_2019: Final[ClassificationKnowledgeBase] = ClassificationKnowledgeBase(
    source=BIBLIOGRAPHIC_REFERENCE,
    version="EULAR/ACR 2019",
    entry_criterion=_ANA_ENTRY,
    domains=tuple(CriterionDomain),
    weighted_criteria=_WEIGHTED_CRITERIA,
    principles=_PRINCIPLES,
    statement=(
        "Los criterios EULAR/ACR 2019 son criterios de clasificación de LES, "
        "no un algoritmo diagnóstico."
    ),
)

__all__ = [
    "BIBLIOGRAPHIC_REFERENCE",
    "DOMAIN_NAMES_ES",
    "EULAR_ACR_2019",
    "ComparisonOperator",
    "CriterionDomain",
    "EvidenceRequirement",
    "EvidenceType",
    "EntryCriterion",
    "LogicalOperator",
    "ProtocolPrinciples",
    "ThresholdRequirement",
    "WeightedCriterion",
]
