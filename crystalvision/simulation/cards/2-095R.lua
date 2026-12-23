-- Rydia (Backup): EX BURST When Rydia enters the field, choose 1 Earth Summon
-- from your Break Zone. Add it to your hand.
local function recall(ctx)
    ctx:return_card_from_break_zone({ type = "Summon", element = "Earth" })
end

return {
    on_enter = recall,
    on_ex_burst = recall,
}
