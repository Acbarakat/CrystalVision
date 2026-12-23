-- Mog (IX) (3-141C): When Mog (IX) enters the field, if you control [Card
-- Name (Eiko)], draw 1 card.
-- 《水》《水》《1》《ダル》, put Mog (IX) into the Break Zone: Choose 1 Forward.
-- Return it to its owner's hand.
return {
    on_enter = function(ctx)
        if ctx:controls_card_name("Eiko") then ctx:draw_cards("mine", 1) end
    end,
    activated = {
        cp_cost = { "Water", "Water", "any" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            local target = ctx:choose_target({ kind = "Forward" })
            if target then target:return_to_hand() end
        end,
    },
}
