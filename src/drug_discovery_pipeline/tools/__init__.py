"""
External tool wrappers for the drug discovery pipeline.

Each module provides a focused capability:
- ``literature_search`` : PubMed / semantic literature mining
- ``patent_search``     : PatentsView API queries
- ``target_lookup``     : UniProt REST API protein lookups
- ``docking``           : AutoDock Vina subprocess wrapper
- ``molecule_generator``: RDKit-based de novo molecule generation
- ``synthesis_checker`` : RDKit SA score & route estimation (optional)
"""
