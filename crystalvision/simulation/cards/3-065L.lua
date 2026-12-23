-- Bartz (3-065L): Bartz has the Jobs of the Forwards you control.
-- If Bartz has 3 Jobs or more, Bartz gains Haste and First Strike.
-- If Bartz has 5 Jobs or more, Bartz gains +3000 power, Brave, and can
-- attack twice in the same turn.
local THREE = { min_source_jobs = 3 }
local FIVE = { min_source_jobs = 5 }
return {
    jobs_of_my_forwards = true,
    conditional_keywords = {
        { keyword = "Haste", condition = THREE },
        { keyword = "First Strike", condition = THREE },
        { keyword = "Brave", condition = FIVE },
    },
    power_grants = { { amount = 3000, scale = "self", condition = FIVE } },
    attack_limit = { amount = 2, condition = FIVE },
}
