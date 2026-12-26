-- Marlene (8-085C): EX BURST When Marlene enters the field, choose 1 [Card
-- Name (Aerith)] or [Card Name (Cloud)] or [Card Name (Tifa)] or [Card Name
-- (Barret)] in your Break Zone. Add it to your hand.
local function recover(ctx)
    ctx:return_card_from_break_zone({ name = { "Aerith", "Cloud", "Tifa", "Barret" } })
end
return { on_enter = recover, on_ex_burst = recover }
