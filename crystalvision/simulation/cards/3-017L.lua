-- Vivi (3-017L): When Vivi enters the field, choose 1 Forward opponent
-- controls. Deal it 4000 damage and 1000 more damage for each card in your
-- opponent's hand.
-- Firaga 《S》《火》《火》《火》《ダル》: Deal 7000 damage to all Forwards.
return {
    on_enter = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(4000 + 1000 * ctx:hand_count("opponent")) end
    end,
    activated = {
        cp_cost = { "Fire", "Fire", "Fire" },
        dull_source = true,
        special_discard = true,
        on_resolve = function(ctx)
            for _, forward in ipairs(ctx:all_matching({ kind = "Forward", scope = "all" })) do
                forward:deal_damage(7000)
            end
        end,
    },
}
