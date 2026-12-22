-- Palom (Apprentice Mage): When Palom attacks, choose 1 Forward opponent
-- controls. Deal it 2000 damage. When Palom deals damage to your opponent, or
-- when the Forward damaged by Palom is put from the field into the Break Zone
-- during the same turn, you may put Palom into the Break Zone. If you do so,
-- search for 1 [Card Name (Palom)], and play it onto the field.
local function trade_up(ctx)
    local palom = ctx:source()
    if palom == nil or not palom:is_on_field() then return end
    if not ctx:may() then return end
    palom:put_in_break_zone()
    ctx:play_card_from_deck("Palom")
end

return {
    on_attack = function(ctx)
        local target = ctx:choose_target({ kind = "Forward", scope = "opponent" })
        if target then target:deal_damage(2000) end
    end,
    on_damage_opponent = trade_up,
    on_damaged_forward_break_zone = trade_up,
}
