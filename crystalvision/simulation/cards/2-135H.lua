-- Porom (Forward): When Porom enters your field other than from your hand,
-- choose 1 Forward of cost 5 or less. You may return it to its owner's hand.
-- Pyroblast 《S》《Dull》, dull 1 active [Card Name (Palom)]: Choose 1 Forward.
-- Deal it 8000 damage.
return {
    on_enter = function(ctx)
        if ctx:entered_from() == "hand" then return end
        local target = ctx:choose_target({ kind = "Forward", max_cost = 5 })
        if target and ctx:may() then target:return_to_hand() end
    end,
    activated = {
        dull_source = true,
        dull_named = "Palom",
        special_discard = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:deal_damage(8000) end
        end,
    },
}
