-- Porom (Apprentice Mage): When Porom or the [Card Name (Palom)] you control
-- is chosen by a Summon or an ability of your opponent, you may return it to
-- its owner's hand. 《Water》《Water》《Dull》, put Porom into the Break Zone:
-- Search for 1 [Card Name (Porom)] and play it onto the field.
local function may_bounce(ctx)
    local chosen = ctx:chosen_target()
    if chosen and chosen:is_on_field() and ctx:may() then chosen:return_to_hand() end
end

return {
    on_chosen_by_opponent = may_bounce,
    on_ally_chosen_by_opponent = function(ctx)
        local chosen = ctx:chosen_target()
        if chosen == nil or chosen:is_source() or not chosen:has_name("Palom") then return end
        may_bounce(ctx)
    end,
    activated = {
        cp_cost = { "Water", "Water" },
        dull_source = true,
        discard_source = true,
        on_resolve = function(ctx)
            ctx:play_card_from_deck("Porom")
        end,
    },
}
