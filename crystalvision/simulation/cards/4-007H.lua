-- Cyan (4-007H): Brave. The [Category (VI)] Forwards other than Cyan you
-- control gain Brave.
-- BLOCKED (not scripted): Bushido: Fang 《S》《ダル》: Choose 1 Forward. At the
-- beginning of your next Main Phase 1, if Cyan is on your field, break it.
-- It needs a delayed auto-ability for the next Main Phase 1 (the engine only
-- has "at the end of this turn").
return {
    static_grants = { { keyword = "Brave", category = "VI", kind = "Forward", exclude_self = true } },
}
