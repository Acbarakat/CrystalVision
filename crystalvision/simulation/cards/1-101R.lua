-- Gippal: EX BURST When Gippal enters the field, all the Forwards you control
-- gain +4000 power until the end of the turn.
local function boost(ctx)
    for _, forward in ipairs(ctx:forwards("mine")) do
        forward:gain_power(4000)
    end
end

return {
    on_enter = boost,
    on_ex_burst = boost,
}
