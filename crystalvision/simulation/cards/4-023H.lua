-- General Leo (4-023H): When General Leo attacks, choose 1 Forward opponent
-- controls. Deal it 2000 damage.
-- Shock 《S》《3》: Deal 5000 damage to all the Forwards opponent controls.
return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(2000) end
    end,
    activated = {
        cp_cost = { "any", "any", "any" },
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "opponent" })) do
                forward:deal_damage(5000)
            end
        end,
    },
}
