-- Palom (3-016H): If a Forward is dealt damage, the damage increases by 1000
-- instead.
-- Meteor 《S》《火》《火》《火》: Choose up to 3 Forwards opponent controls. Deal
-- 1 of them 6000 damage, 1 of them 4000 damage, and 1 of them 2000 damage.
local AMOUNTS = { 6000, 4000, 2000 }
return {
    damage_modifiers = { { amount = 1000, scope = "all" } },
    activated = {
        cp_cost = { "Fire", "Fire", "Fire" },
        special_discard = true,
        on_resolve = function(ctx)
            -- Amounts follow the order the targets were chosen in (Game
            -- Research ruling); a target gone on resolution keeps its slot.
            local targets = ctx:choose_targets({
                kind = "Forward", scope = "opponent", count = 3, up_to = true, slots = true,
            })
            for index = 1, 3 do
                local target = targets[index]
                if target then target:deal_damage(AMOUNTS[index]) end
            end
        end,
    },
}
