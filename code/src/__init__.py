"""Codigo LEGACY en cuarentena — NO forma parte del pipeline agnostico.

Modulos aqui contienen vocabulario/categorias de UN dominio especifico
(reliquias de revisiones anteriores) y NO deben importarse desde el pipeline:
romperian el contrato agnostico entre revisiones.

- educational_ct_analysis.py: analisis 100% del dominio "educacion +
  pensamiento critico" (niveles K-12..HE, dimensiones de CT, herramientas
  de IA tipo ChatGPT). Estaba huerfano (ningun modulo lo importaba); se
  movio aqui para que no pueda invocarse por accidente. Si se necesita su
  funcionalidad, reescribir de forma agnostica (derivar del protocolo via
  src.review_protocol, como Fase 7/7a) en lugar de reactivarlo tal cual.
"""
