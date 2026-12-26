-- Zack (4-013C): EX BURST When Zack enters the field, choose 1 [Card Name
-- (Cloud)] or [Job (SOLDIER)] in your Break Zone. Add it to your hand.
local function recover(ctx)
    local cards = ctx:select_cards({ any_of = { { name = "Cloud" }, { job = "SOLDIER" } } })
    if cards[1] then ctx:add_to_hand(cards[1]) end
end

return {
    on_enter = recover,
    on_ex_burst = recover,
}
