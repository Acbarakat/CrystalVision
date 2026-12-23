-- Rem (3-072R): EX BURST When Rem enters the field, choose 1 [Category
-- (TYPE-0)] card from your Break Zone. Add it to your hand.
local function rem(ctx)
    local cards = ctx:select_cards({ zone = "break_zone", category = "TYPE-0" })
    if cards[1] then ctx:add_to_hand(cards[1]) end
end
return { on_enter = rem, on_ex_burst = rem }
