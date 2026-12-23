-- Machina (3-022H): When the Forward damaged by Machina is put from the field
-- into the Break Zone on the same turn, choose 1 Forward opponent controls.
-- Deal it 4000 damage.
-- Guardian Blades 《S》《火》《火》《火》《ダル》: Choose 1 Forward opponent
-- controls. Deal it 8000 damage, and deal 4000 damage to all the other
-- Forwards opponent controls.
return {
    on_damaged_forward_break_zone = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(4000) end
    end,
    activated = {
        cp_cost = { "Fire", "Fire", "Fire" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
            if not target then return end
            local others = ctx:all_matching({ kind = "Forward", scope = "opponent" })
            target:deal_damage(8000)
            for _, forward in ipairs(others) do
                if not forward:same_as(target) then forward:deal_damage(4000) end
            end
        end,
    },
}
