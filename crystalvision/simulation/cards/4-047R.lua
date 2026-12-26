-- Remedi (4-047R): If you control [Card Name (Cid Randell)], Remedi gains
-- +1000 power.
-- When your opponent plays a Character onto the field other than from his/her
-- hand, if your opponent doesn't pay 《2》, break it.
return {
    power_grants = { { amount = 1000, scale = "self", control_name = "Cid Randell" } },
    character_enter_filter = { scope = "opponent" },
    on_character_enter = function(ctx)
        -- A card a search set aside has no zone; it came from the deck.
        if ctx:entered_from() == "hand" then return end
        local entered = ctx:entered()
        if not entered or not entered:is_on_field() then return end
        if not ctx:may_pay({ "any", "any" }, "opponent") then entered:destroy() end
    end,
}
