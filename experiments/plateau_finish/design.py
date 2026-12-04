"""Two new paired panels, double the size of each previous confirmation panel."""
from experiments.bilateral_finish.design import CELLS, FAMILIES, GROUP_SIZE, ROLES as OLD_ROLES, objective, parameters

PANELS={"confirm-a":(20971520,202612051201),"confirm-b":(20971520,202612051202)}
ROLES=(*OLD_ROLES,"plateau")
