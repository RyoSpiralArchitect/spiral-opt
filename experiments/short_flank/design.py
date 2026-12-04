"""Twice as many centers per confirmation as the preceding plateau study."""
from experiments.plateau_finish.design import CELLS,FAMILIES,GROUP_SIZE,ROLES as PRIOR_ROLES,objective,parameters

PANELS={"confirm-a":(41943040,202612051301),"confirm-b":(41943040,202612051302)}
ROLES=(*PRIOR_ROLES,"short_flank")
