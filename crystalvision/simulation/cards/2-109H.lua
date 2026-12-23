-- Golbez (cost 8): The cost to play Golbez onto the field is reduced by 2 for
-- each [Job (Archfiend)] of different name put into your Break Zone.
-- When Golbez attacks, select 1 from the following. "Choose 1 Forward. Dull
-- it." "Deal all Forwards opponent controls 3000 damage." "Choose 1
-- [Job (Archfiend)] from your Break Zone. Add it to your hand."
local MODES = {
    "Choose 1 Forward. Dull it.",
    "Deal all Forwards opponent controls 3000 damage.",
    "Choose 1 [Job (Archfiend)] from your Break Zone. Add it to your hand.",
}

return {
    cost_reduction_per_break_zone = { job = "Archfiend", amount = 2 },
    on_attack = function(ctx)
        -- A mode whose "choose" has nothing to choose cannot be selected.
        local mode = ctx:select_mode(MODES, {
            ctx:has_target({ kind = "Forward" }),
            true,
            ctx:has_break_zone_card({ type = "Character", job = "Archfiend" }),
        })
        if mode == 1 then
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:dull() end
        elseif mode == 2 then
            ctx:deal_damage_opponent_forwards(3000)
        elseif mode == 3 then
            ctx:return_card_from_break_zone({ type = "Character", job = "Archfiend" })
        end
    end,
}
