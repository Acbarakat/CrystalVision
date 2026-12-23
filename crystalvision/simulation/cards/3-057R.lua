-- Seven (3-057R): The [Job (Class Zero Cadet)] Forwards you control cannot
-- be blocked by a Forward of cost 4 or more.
-- Snakebite 《S》: Choose 1 special ability or auto ability. Cancel its
-- effect.
local KINDS = { special = true, auto = true }
return {
    cannot_be_blocked_by = { { kind = "Forward", job = "Class Zero Cadet", blocker_min_cost = 4 } },
    activated = {
        special_discard = true,
        -- Needs a special or auto ability on the stack to choose.
        condition = function(ctx) return ctx:has_stack_ability(KINDS) end,
        on_resolve = function(ctx)
            ctx:cancel_stack_ability(KINDS)
        end,
    },
}
