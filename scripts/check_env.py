import torch, torch_geometric, rdkit, Bio, transformers

print("torch:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
print("torch_geometric:", torch_geometric.__version__)
print("rdkit:", rdkit.__version__)
print("biopython:", Bio.__version__)
print("transformers:", transformers.__version__)

from torch_geometric.nn import GCNConv, GATConv
from torch_geometric.explain import Explainer, GNNExplainer
from rdkit import Chem
print("Test molecule atoms:", Chem.MolFromSmiles("CCO").GetNumAtoms())
try:
    import arpeggio
    print("arpeggio: OK")
except ImportError:
    print("arpeggio: NOT installed")