-- Squall (Ice, 1-041L): When Squall blocks or is blocked, choose 1 Forward.
-- You may deal it 6000 damage.
-- Renzokuken 《S》《氷》: Squall gains First Strike until the end of the turn.
local function block_strike(ctx)
    local target = ctx:choose_target({ kind = "Forward" })
    if target and ctx:may() then
        target:deal_damage(6000)
    end
end

return {
    -- Printed First Strike/Haste/Brave are only granted by its abilities.
    script_keywords_only = true,
    on_block = block_strike,
    on_blocked = block_strike,
    activated = {
        cp_cost = { "Ice" },
        special_discard = true,
        on_resolve = function(ctx)
            ctx:source():grant_keyword("First Strike")
        end,
    },
}
